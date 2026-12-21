"""Summarize the archived predictions used by the revised Qiita article."""

import argparse
import csv
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing

from src.common import fingerprint, read_json, run_path, write_json
from src.evaluate import OUTPUT, TRUTH, collect, parse_fenced_answer, scores
from src.infer import BASE, CRITERIA

PRIMARY_CONDITIONS = ("url", "image", "both", "criteria")
CONDITION_NAMES = {"url": "URL", "image": "画像", "both": "URL＋画像", "criteria": "URL＋画像＋判断基準"}
RUN_NAMES = {
    "4b": "4B・三択",
    "27b": "27B・三択",
    "27b-url-binary": "27B・二択・思考オフ",
    "27b-url-thinking": "27B・二択・思考オン",
    "27b-vision-binary": "27B・二択・思考オフ",
    "27b-vision-thinking": "27B・二択・思考オン",
}


def open_readonly(path):
    return closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True))


def review_run(path, truth, conditions, reference, expected_inputs):
    with open_readonly(path) as db:
        metadata = dict((key, json.loads(val)) for key, val in db.execute("select key,value from metadata"))
        identity = metadata["identity"]
        settings = identity["settings"]
        if identity["dataset_sha256"] != reference["dataset_sha256"]:
            raise ValueError(f"Cohort changed in {path.name}")
        if identity.get("inputs_sha256", expected_inputs) != expected_inputs:
            raise ValueError(f"Input manifest changed in {path.name}")
        sessions = db.execute("select min(started),max(finished) from sessions").fetchone()
        if any(t is None for t in sessions):
            raise ValueError(f"No completed session in {path.name}")
        by_condition, correct = {}, {}
        for condition in conditions:
            completed = list(db.execute("select id,elapsed,tokens from predictions where condition=?", (condition,)))
            metrics, _, correct[condition] = collect(db, truth, condition, settings["max_new_tokens"])
            if {id_ for id_, _, _ in completed} != truth.keys() or metrics["counts"]["runtime_error"]:
                raise ValueError(f"Incomplete predictions in {path.name}/{condition}")
            metrics["max_seconds"] = max(seconds for _, seconds, _ in completed)
            if "vision_variant" in settings:
                gen = db.execute("select id,reasoning_present,finish_reason from generation where condition=?", (condition,))
                generation = {id_: (thinking, finish) for id_, thinking, finish in gen}
                if generation.keys() != truth.keys():
                    raise ValueError(f"Incomplete generation metadata in {path.name}/{condition}")
                metrics["reasoning_responses"] = sum(thinking for thinking, _ in generation.values())
                metrics["finish_reasons"] = dict(Counter(reason for _, reason in generation.values()))
            by_condition[condition] = metrics
    elapsed = sessions[1] - sessions[0]
    return {"identity": identity, "runtime": metadata["runtime"], "conditions": by_condition,
            "elapsed_seconds": elapsed, "completed_per_second": len(truth) * len(conditions) / elapsed}, correct


def review_fences(path, truth):
    matrices = {mode: {key: dict.fromkeys(OUTPUT, 0) for key in TRUTH} for mode in ("strict", "fence_removed")}
    with open_readonly(path) as db:
        for id_, status, answer, raw in db.execute("select id,status,answer,raw from predictions where condition='image'"):
            strict = json.loads(answer)["prediction"] if status == "ok" else status
            parsed = parse_fenced_answer(raw) if status == "format_error" else None
            matrices["strict"][truth[id_]][strict] += 1
            matrices["fence_removed"][truth[id_]][parsed["prediction"] if parsed else strict] += 1
    return {name: {"matrix": matrix, "all": scores(matrix, False)} for name, matrix in matrices.items()}


def review_examples(root, truth, urls):
    def answers(path, condition):
        with open_readonly(path) as db:
            return {id_: json.loads(raw) for id_, raw in db.execute(
                "select id,answer from predictions where condition=? and status='ok'", (condition,))}

    base_27b = root / "evaluation-27b-cuda.sqlite"
    url = answers(base_27b, "url")
    both = answers(base_27b, "both")
    binary = answers(root / "url-followup/evaluation-binary.sqlite", "url")
    small = answers(root / "evaluation-4b.sqlite", "url")
    cases = [
        next(id_ for id_, label in sorted(truth.items()) if label == "phishing" and id_ in both
             and url[id_]["prediction"] == "uncertain" and both[id_]["prediction"] == "phishing"
             and any(re.search(r"(?:ページ|サイト)(?:の)?(?:内容|本文)|フォーム|画面", line)
                     for line in url[id_]["uncertainties"])),
        next(id_ for id_, label in sorted(truth.items()) if label == "legitimate" and id_ in binary
             and url[id_]["prediction"] == "uncertain" and binary[id_]["prediction"] == "phishing"
             and any(re.search(r"運営|所有者|管理者|公式|正規性", line) for line in binary[id_]["uncertainties"])),
        next(id_ for id_, label in sorted(truth.items()) if label == "legitimate" and id_ in small
             and urls[id_].startswith("https://") and small[id_]["prediction"] == "legitimate"
             and any(re.search(r"証明書.{0,8}有効|有効.{0,8}証明書", line) for line in small[id_]["evidence"])),
    ]
    write_json(run_path("results", "private", "article-example-ids.json"), {
        "url_abstention_with_image": cases[0], "binary_false_positive": cases[1], "unverified_certificate": cases[2],
    })
    return len(cases)


def evaluate(primary_only=False):
    data = run_path("data")
    summary = read_json(data / "processed/evaluation-summary.json")
    inputs = read_json(data / "processed/evaluation-inputs.json")
    labels = read_json(data / "manifests/evaluation-labels.json")
    frozen = read_json(data / "manifests/evaluation-private.json")
    truth = {row["id"]: row["label"] for row in labels}
    if (fingerprint(labels) != summary["labels_sha256"] or fingerprint(frozen) != summary["selection_sha256"]
            or inputs != [{"id": row["id"], "url": row["url"]} for row in frozen]
            or labels != [{"id": row["id"], "label": row["label"]} for row in frozen]):
        raise ValueError("Inputs and labels must match the original frozen cohort")
    root = run_path("results", "predictions")
    base_27b = root / "evaluation-27b-cuda.sqlite"
    with open_readonly(base_27b) as db:
        reference = json.loads(db.execute("select value from metadata where key='identity'").fetchone()[0])
    if reference["dataset_sha256"] != fingerprint(summary):
        raise ValueError("The reference prediction database uses a different cohort")
    sources = {
        "4b": (root / "evaluation-4b.sqlite", PRIMARY_CONDITIONS),
        "27b": (base_27b, PRIMARY_CONDITIONS),
        "27b-url-binary": (root / "url-followup/evaluation-binary.sqlite", ("url",)),
        "27b-url-thinking": (root / "url-followup/evaluation-binary-thinking.sqlite", ("url",)),
    }
    if not primary_only:
        sources.update({
            "27b-vision-binary": (root / "vision-followup/evaluation-binary.sqlite", ("both", "criteria")),
            "27b-vision-thinking": (root / "vision-followup/evaluation-binary-thinking.sqlite", ("both", "criteria")),
        })
    runs, correct, flat = {}, {}, []
    for name, (path, conditions) in sources.items():
        runs[name], correct[name] = review_run(path, truth, conditions, reference, fingerprint(inputs))
        for condition, metrics in runs[name]["conditions"].items():
            flat.append({"run": name, "condition": condition, **metrics["all"],
                         **{f"output_{label}": frequency for label, frequency in metrics["counts"].items()},
                         "median_seconds": metrics["median_seconds"], "max_seconds": metrics["max_seconds"],
                         "peak_vram_mib": metrics["peak_vram_mib"]})
    binary_prompt = fingerprint([BASE.with_name("url-binary.txt").read_text(encoding="utf-8"),
                                CRITERIA.read_text(encoding="utf-8")])
    for name in sources.keys() - {"4b", "27b"}:
        identity = runs[name]["identity"]
        if (identity["prompts_sha256"] != binary_prompt or identity["allowed_labels"] != list(TRUTH)
                or any(identity[key] != reference[key] for key in ("model", "revision", "batch_size", "gguf_backend"))):
            raise ValueError(f"Inconsistent binary comparison settings for {name}")
    paired = {}
    modality_runs = {"url": "url"}
    if not primary_only:
        modality_runs.update(both="vision", criteria="vision")
    for condition, modality in modality_runs.items():
        original = correct["27b"][condition]
        off = correct[f"27b-{modality}-binary"][condition]
        on = correct[f"27b-{modality}-thinking"][condition]
        paired[condition] = {"binary_vs_three_way": {"gained": len(off - original), "lost": len(original - off)},
                             "thinking_vs_off": {"gained": len(on - off), "lost": len(off - on)}}
    output = run_path("results", "metrics", "article-review", "primary" if primary_only else "full")
    fences = review_fences(root / "evaluation-4b.sqlite", truth)
    examples = review_examples(root, truth, {row["id"]: row["url"] for row in inputs})
    write_json(output / "metrics.json", {"runs": runs, "paired": paired, "fence_check_4b_image": fences,
                                        "reviewed_examples": examples})
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    lines = ["| 実行 | 入力 | 正解率 | 検出率 | 誤検知率 | 保留 | 形式エラー | 中央値（秒） | 最大値（秒） | GPU（GiB） |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in flat:
        label = RUN_NAMES[row["run"]]
        condition = CONDITION_NAMES[row["condition"]]
        lines.append(f"| {label} | {condition} | {row['accuracy']:.1%} | {row['recall']:.1%} | {row['fpr']:.1%} | "
                     f"{row['output_uncertain']} | {row['output_format_error']} | {row['median_seconds']:.2f} | "
                     f"{row['max_seconds']:.2f} | {row['peak_vram_mib'] / 1024:.1f} |")
    table = "\n".join(lines) + "\n"
    (output / "table.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-only", action="store_true", help="Summarize previously completed runs")
    evaluate(parser.parse_args().primary_only)
