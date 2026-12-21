import argparse
import json
import os
import random
import sqlite3
import statistics
import time
from itertools import batched, zip_longest
from pathlib import Path

from src.common import config, fingerprint, read_json, run_path
from src.fetch import MODELS

BASE = Path("prompts/base.txt")
CRITERIA = Path("prompts/criteria.txt")
SHOPPING = Path("prompts/shopping.txt")
LABELS = ("legitimate", "phishing", "uncertain")
URL_VARIANTS = ("neutral-example", "binary", "three-thinking", "binary-thinking")
FOLLOWUP_REASONING_BUDGET = 512
RECOVERABLE = (RuntimeError, OSError, ValueError)


def parse_answer(raw, labels=LABELS):
    if not isinstance(raw, str):
        return None
    try:
        answer = json.loads(raw.strip())
    except (ValueError, TypeError):
        return None
    if not isinstance(answer, dict) or set(answer) != {"prediction", "confidence", "evidence", "uncertainties"}:
        return None
    if answer["prediction"] not in labels or type(answer["confidence"]) is not int:
        return None
    if not 0 <= answer["confidence"] <= 100:
        return None
    for key in ("evidence", "uncertainties"):
        if not isinstance(answer[key], list) or not all(isinstance(s, str) for s in answer[key]):
            return None
    return answer


def prompt_messages(sample, condition, base, criteria, image=None):
    content = []
    if condition != "image":
        content.append({"type": "text", "text": "資料のURL文字列\n" + json.dumps(sample["url"], ensure_ascii=False)})
    if condition != "url":
        if image is None:
            raise ValueError("Image condition requires a decoded image")
        content.append({"type": "image", "image": image})
    return [
        {"role": "system", "content": base + ("\n" + criteria if condition == "criteria" else "")},
        {"role": "user", "content": content},
    ]


class LocalQwen:
    def __init__(self, model_path, settings):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        if settings["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA device does not support BF16")
        torch.manual_seed(settings["seed"])
        self.torch = torch
        self.transformers = transformers
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=getattr(torch, settings["dtype"]), device_map={"": 0},
            trust_remote_code=False, local_files_only=True, use_safetensors=True,
        ).eval()
        self.limit = settings["max_new_tokens"]
        self.gpu = torch.cuda.get_device_name()
        self.runtime = {"gpu": self.gpu, "torch": self.torch.__version__,
                        "torch_cuda": self.torch.version.cuda, "transformers": self.transformers.__version__}
        self.answer_constraint = None
        if settings.get("image_output") == "schema":
            from src.structured_output import AnswerConstraint

            self.answer_constraint = AnswerConstraint(self.processor.tokenizer, self.model.generation_config.eos_token_id)
            self.runtime["lm_format_enforcer"] = self.answer_constraint.version

    def generate(self, inputs):
        options = {}
        if self.answer_constraint is not None:
            options["prefix_allowed_tokens_fn"] = self.answer_constraint.prefix_filter(inputs.input_ids.shape[1])
        return self.model.generate(**inputs, do_sample=False, max_new_tokens=self.limit, **options)

    def predict(self, messages):
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            generated = self.generate(inputs)[0, inputs.input_ids.shape[1]:]
        torch.cuda.synchronize()
        raw = self.processor.decode(generated, skip_special_tokens=True)
        return raw, time.perf_counter() - start, torch.cuda.max_memory_allocated(), len(generated)

    def predict_many(self, conversations):
        short, long = [], []
        for index, messages in enumerate(conversations):
            text_length = sum(len(item["text"]) for item in messages[-1]["content"] if item["type"] == "text")
            (long if text_length > 540 else short).append(index)
        if not long or len(conversations) <= 4:
            return self.predict_padded(conversations)
        # Keep very long URLs out of wide batches so their padding does not
        # inflate all other sequences on a WDDM GPU.
        results = [None] * len(conversations)
        for group in (short, *batched(long, 4)):
            if group:
                values = self.predict_padded([conversations[i] for i in group])
                for i, value in zip(group, values, strict=True):
                    results[i] = value
        return results

    def predict_padded(self, conversations):
        torch = self.torch
        torch.cuda.synchronize()
        capacity = torch.cuda.get_device_properties(0).total_memory
        reserved = torch.cuda.memory_reserved()
        if reserved > capacity * .75 and reserved - torch.cuda.memory_allocated() > 2 * 2**30:
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
            processor_kwargs={"text_kwargs": {"padding": True, "padding_side": "left"}},
        ).to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            generated = self.generate(inputs)[:, inputs.input_ids.shape[1]:].tolist()
        torch.cuda.synchronize()
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())
        rows = []
        for tokens in generated:
            end = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
            rows.append(tokens[:end])
        decoded = self.processor.batch_decode(rows, skip_special_tokens=True)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
        return [(raw, elapsed, peak, len(tokens)) for raw, tokens in zip(decoded, rows, strict=True)]


def job_batches(jobs, conditions, batch_size):
    if batch_size == 1:
        yield from batched(jobs, 1)
        return
    by_condition = {name: [] for name in conditions}
    for job in jobs:
        by_condition[job[1]].append(job)
    for round_ in zip_longest(*(batched(group, batch_size) for group in by_condition.values()), fillvalue=()):
        for group in round_:
            if group:
                yield group


def session_batches(jobs, conditions, batch_size, seen, chunk_size):
    pending = []
    remaining = len(jobs) if chunk_size is None else chunk_size
    for group in job_batches(jobs, conditions, batch_size):
        batch = [job for job in group if (job[0]["id"], job[1]) not in seen][:remaining]
        if batch:
            pending.append(batch)
            remaining -= len(batch)
        if remaining == 0:
            break
    return pending


def run(model, phase, limit, retry_runtime_errors=False, chunk_size=None, batch_size=1,
        gguf_backend="vulkan", url_variant=None, vision_variant=None, image_output=None):
    from PIL import Image

    settings = config()
    original_conditions = settings["conditions"]
    bundle = run_path("data", "processed")
    samples = read_json(bundle / f"{phase}-inputs.json")
    if any(set(row) != {"id", "url"} for row in samples) or len({row["id"] for row in samples}) != len(samples):
        raise ValueError("Input manifest must have one ID and URL per sample")
    followup = url_variant or vision_variant or image_output
    inputs_sha256 = fingerprint(samples) if followup else None
    if limit is not None:
        samples = samples[:limit]
    base = BASE.read_text(encoding="utf-8")
    labels = LABELS
    if image_output:
        settings.update(conditions=["image"], image_output=image_output)
        if image_output == "schema":
            from src.structured_output import ANSWER_SCHEMA

            settings["schema_sha256"] = fingerprint(ANSWER_SCHEMA)
    elif followup:
        if vision_variant:
            settings.update(conditions=["both", "criteria"], vision_variant=vision_variant)
        else:
            settings.update(conditions=["url"], url_variant=url_variant)
        if followup.startswith("binary"):
            base = Path("prompts/url-binary.txt").read_text(encoding="utf-8")
            labels = LABELS[:2]
        elif url_variant == "neutral-example":
            old_example = '"prediction":"uncertain"'
            if base.count(old_example) != 1:
                raise ValueError("Expected one uncertain label in the original JSON example")
            base = base.replace(old_example, '"prediction":"<label>"')
        if followup.endswith("-thinking"):
            settings["reasoning_budget"] = FOLLOWUP_REASONING_BUDGET
            settings["max_new_tokens"] += FOLLOWUP_REASONING_BUDGET + 8
    if phase == "shopping":
        base += "\n" + SHOPPING.read_text(encoding="utf-8")
    criteria = CRITERIA.read_text(encoding="utf-8")
    model_path = Path("data/models") / model
    revision = (model_path / "revision.txt").read_text(encoding="utf-8").strip()
    stratum_path = bundle / f"{phase}-summary.json"
    identity = {
        "phase": phase, "model": MODELS[model], "revision": revision,
        "settings": settings, "prompts_sha256": fingerprint([base, criteria]),
        "dataset_sha256": fingerprint(read_json(stratum_path)),
    }
    if batch_size != 1:
        identity["batch_size"] = batch_size
    variant = "-cuda" if model == "27b" and gguf_backend == "cuda" else ""
    if variant:
        identity["gguf_backend"] = gguf_backend
    if followup:
        identity["inputs_sha256"] = inputs_sha256
        identity["allowed_labels"] = list(labels)
    job_conditions = original_conditions if image_output else settings["conditions"]
    jobs = [(row, condition) for row in samples for condition in job_conditions]
    random.Random(settings["seed"]).shuffle(jobs)
    if image_output:
        jobs = [job for job in jobs if job[1] == "image"]
    output = run_path("results", "predictions", f"{phase}-{model}{variant}.sqlite")
    progress_name = f"{phase}/{model}"
    if followup:
        if image_output:
            study = "image-output"
        else:
            study = "vision-followup" if vision_variant else "url-followup"
        output = output.parent / study / f"{phase}-{followup}.sqlite"
        progress_name += f"/{study}/{followup}"
    output.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(output) as db:
        db.execute("create table if not exists metadata (key text primary key, value text not null)")
        db.execute("""create table if not exists predictions (
            id text, condition text, status text, raw text, answer text,
            elapsed real, gpu_bytes integer, tokens integer, error text,
            primary key(id, condition))""")
        db.execute("""create table if not exists runtime_attempt_errors (
            occurred real, id text, condition text, error text)""")
        if vision_variant:
            db.execute("""create table if not exists generation (
                id text, condition text, finish_reason text, reasoning_present integer not null,
                primary key(id, condition))""")
        elif url_variant:
            db.execute("""create table if not exists generation (
                id text primary key, finish_reason text, reasoning_present integer not null)""")
        prior = db.execute("select value from metadata where key='identity'").fetchone()
        if prior and json.loads(prior[0]) != identity:
            raise ValueError("Configuration, source manifest or model changed. Preserve the old run before restarting.")
        db.execute("insert or ignore into metadata values ('identity', ?)", (json.dumps(identity),))
        db.commit()
        keep = " where status!='runtime_error'" if retry_runtime_errors else ""
        seen = set(db.execute("select id, condition from predictions" + keep))
        count_pending = sum((sample["id"], c) not in seen for sample, c in jobs)
        if not count_pending:
            print(f"{progress_name}: all {len(jobs)} predictions saved", flush=True)
            return
        groups = session_batches(jobs, settings["conditions"], batch_size, seen, chunk_size)
        loader_started = time.perf_counter()
        if model == "27b":
            from src.gguf import GgufQwen
            engine = GgufQwen(model_path, settings, batch_size, gguf_backend)
        else:
            engine = LocalQwen(model_path, settings)
        load_seconds = time.perf_counter() - loader_started
        runtime = engine.runtime
        prior_runtime = db.execute("select value from metadata where key='runtime'").fetchone()
        if prior_runtime and json.loads(prior_runtime[0]) != runtime:
            raise ValueError("Runtime changed since the existing predictions")
        db.execute("insert or ignore into metadata values ('runtime', ?)", (json.dumps(runtime),))
        db.execute("create table if not exists sessions (started real, load_seconds real, finished real)")
        session = db.execute("insert into sessions values (?, ?, null)", (time.time() - load_seconds, load_seconds)).lastrowid
        db.commit()
        def make_messages(sample, condition):
            image = None
            if condition != "url":
                with Image.open(bundle / "images" / f"{sample['id']}.png") as decoded:
                    image = decoded.convert("RGB")
            return prompt_messages(sample, condition, base, criteria, image)

        durations = []
        done = 0
        try:
            for batch_number, group in enumerate(groups, 1):
                start = time.perf_counter()
                messages, ready, outcomes = [], [], {}
                for index, (sample, condition) in enumerate(group):
                    try:
                        messages.append(make_messages(sample, condition))
                        ready.append(index)
                    except RECOVERABLE as exc:
                        outcomes[index] = exc
                if messages:
                    try:
                        predictions = engine.predict_many(messages) if len(messages) > 1 else [engine.predict(messages[0])]
                    except RECOVERABLE as exc:
                        predictions = [exc] * len(messages)
                    outcomes.update(zip(ready, predictions, strict=True))
                rows = []
                generations = []
                for index, (sample, condition) in enumerate(group):
                    result = outcomes[index]
                    if isinstance(result, Exception):
                        rows.append((sample["id"], condition, "runtime_error", None, "null",
                                     time.perf_counter() - start, None, None, type(result).__name__))
                        continue
                    raw, elapsed, gpu, tokens = result[:4]
                    if vision_variant:
                        generations.append((sample["id"], condition, *result[4:]))
                    elif url_variant:
                        generations.append((sample["id"], *result[4:]))
                    answer = parse_answer(raw, labels)
                    status = "ok" if answer is not None else "format_error"
                    rows.append((sample["id"], condition, status, raw, json.dumps(answer, ensure_ascii=False),
                                 elapsed, gpu, tokens, None))
                db.executemany("""insert into predictions values (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    on conflict(id, condition) do update set status=excluded.status, raw=excluded.raw,
                    answer=excluded.answer, elapsed=excluded.elapsed, gpu_bytes=excluded.gpu_bytes,
                    tokens=excluded.tokens, error=excluded.error""", rows)
                db.executemany("insert into runtime_attempt_errors values (?, ?, ?, ?)",
                               [(time.time(), row[0], row[1], row[8]) for row in rows if row[8]])
                if vision_variant:
                    db.executemany("insert into generation values (?, ?, ?, ?)", generations)
                elif url_variant:
                    db.executemany("insert into generation values (?, ?, ?)", generations)
                db.commit()
                done += len(rows)
                durations.append((time.perf_counter() - start) / len(rows))
                if batch_number <= 4 or batch_number % 10 == 0 or batch_number == len(groups):
                    eta = statistics.mean(durations) * (count_pending - done)
                    last = rows[-1]
                    tag = " last_error=" + last[8] if last[8] else ""
                    print(f"{progress_name} {len(jobs) - count_pending + done}/{len(jobs)}"
                          f" last={last[1]}:{last[2]}/{last[5]:.2f}s ETA={eta / 60:.1f}m{tag}", flush=True)
                if done >= 4 and not db.execute("select 1 from predictions where status!='runtime_error' limit 1").fetchone():
                    raise RuntimeError("All first predictions failed. Inspect the local engine before retrying.")
                if model == "27b" and engine.server.poll() is not None:
                    raise RuntimeError("llama.cpp exited during inference. Resume with --retry-runtime-errors.")
            db.execute("update sessions set finished=? where rowid=?", (time.time(), session))
            db.commit()
        finally:
            if model == "27b":
                engine.close()


def main():
    parser = argparse.ArgumentParser(description="Offline Qwen inference with per-item checkpoints")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("phase", choices=("pilot", "evaluation", "shopping"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-runtime-errors", action="store_true")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gguf-backend", choices=("vulkan", "cuda"), default="vulkan")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--url-variant", choices=URL_VARIANTS)
    variants.add_argument("--vision-variant", choices=("binary", "binary-thinking"))
    variants.add_argument("--image-output", choices=("control", "schema"))
    args = parser.parse_args()
    if args.chunk_size is not None and args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if (args.url_variant or args.vision_variant) and (args.model != "27b" or args.gguf_backend != "cuda"
                                                     or args.phase == "shopping"):
        parser.error("Follow-up variants require the 27b CUDA evaluation or pilot")
    if args.image_output and (args.model != "4b" or args.phase == "shopping"):
        parser.error("--image-output requires the 4b evaluation or pilot")
    from filelock import FileLock

    lock = Path("results/predictions/gpu.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock, timeout=0):
        run(args.model, args.phase, args.limit, args.retry_runtime_errors, args.chunk_size, args.batch_size,
            args.gguf_backend, args.url_variant, args.vision_variant, args.image_output)


if __name__ == "__main__":
    main()
