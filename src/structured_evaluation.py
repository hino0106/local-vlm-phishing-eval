"""Compare 4B image-only inference with and without constrained JSON output."""

import argparse
import csv
import json
import statistics
from collections import Counter

from src.article_metrics import open_readonly, review_run
from src.common import fingerprint, read_json, run_path, write_json
from src.structured_output import ANSWER_SCHEMA


def evaluate(phase):
    dataset = run_path("data", "processed")
    summary = read_json(dataset / f"{phase}-summary.json")
    inputs = read_json(dataset / f"{phase}-inputs.json")
    label_rows = read_json(run_path("data", "manifests", f"{phase}-labels.json"))
    truth = {row["id"]: row["label"] for row in label_rows}
    if fingerprint(label_rows) != summary["labels_sha256"] or {row["id"] for row in inputs} != truth.keys():
        raise ValueError("Inputs and labels differ from the frozen cohort")

    root = run_path("results", "predictions")
    with open_readonly(root / f"{phase}-4b.sqlite") as db:
        original = json.loads(db.execute("select value from metadata where key='identity'").fetchone()[0])
    if original["dataset_sha256"] != fingerprint(summary):
        raise ValueError("The original evaluation uses a different cohort")

    runs, correct_sets, flat = {}, {}, []
    for variant in ("control", "schema"):
        path = root / "image-output" / f"{phase}-{variant}.sqlite"
        run, correct = review_run(path, truth, ("image",), original, fingerprint(inputs))
        identity = run["identity"]
        settings = identity["settings"]
        if (settings["image_output"] != variant or settings["conditions"] != ["image"]
                or any(identity[key] != original[key] for key in ("revision", "model", "prompts_sha256"))):
            raise ValueError(f"Model or prompt differs from the original in {variant}")
        if variant == "schema" and settings["schema_sha256"] != fingerprint(ANSWER_SCHEMA):
            raise ValueError("Schema changed after inference")

        run["extra_schema_violations"] = 0
        with open_readonly(path) as db:
            generation = db.execute("select tokens from predictions").fetchall()
            run["median_generated_tokens"] = statistics.median(tokens for (tokens,) in generation)
            if variant == "schema":
                failures = Counter()
                for (raw,) in db.execute("select raw from predictions where status='format_error'"):
                    try:
                        json.loads(raw or "")
                    except json.JSONDecodeError as exc:
                        reason = "unescaped_control_character" if exc.msg.startswith("Invalid control character") else "invalid_json"
                    else:
                        reason = "field_validation"
                    failures[reason] += 1
                run["schema_format_failure_causes"] = dict(failures)
                for raw, answer in db.execute("select raw,answer from predictions where status='ok'"):
                    pairs = json.loads(raw, object_pairs_hook=lambda items: items)
                    parsed = json.loads(answer)
                    run["extra_schema_violations"] += len(pairs) != 4 or any(
                        len(parsed[key]) > 2 for key in ("evidence", "uncertainties"))
        runs[variant] = run
        correct_sets[variant] = correct["image"]
        result = run["conditions"]["image"]
        flat.append({"variant": variant, "n": len(truth), "format_errors": result["counts"]["format_error"],
                     "format_error_rate": result["format_error_rate"], "correct": len(correct["image"]),
                     "accuracy": result["all"]["accuracy"], "recall": result["all"]["recall"],
                     "fpr": result["all"]["fpr"], "uncertain": result["counts"]["uncertain"],
                     "format_errors_at_token_limit": result["json_error_types"].get("generation_limit_reached", 0),
                     "median_seconds": result["median_seconds"], "max_seconds": result["max_seconds"],
                     "peak_vram_mib": result["peak_vram_mib"], "elapsed_seconds": run["elapsed_seconds"],
                     "requests_per_second": run["completed_per_second"],
                     "median_generated_tokens": run["median_generated_tokens"]})

    control, schema = runs["control"]["identity"], runs["schema"]["identity"]
    skip = {"image_output", "schema_sha256"}
    if (control.get("batch_size", 1) != schema.get("batch_size", 1)
            or {k: v for k, v in control["settings"].items() if k not in skip}
            != {k: v for k, v in schema["settings"].items() if k not in skip}):
        raise ValueError("Control and schema runs must use the same sampling and batching settings")
    target = run_path("results", "metrics", "image-output", phase)
    write_json(target / "metrics.json", {"schema": ANSWER_SCHEMA, "runs": runs,
                                        "gained_correct": len(correct_sets["schema"] - correct_sets["control"]),
                                        "lost_correct": len(correct_sets["control"] - correct_sets["schema"])})
    with (target / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)

    labels = {"control": "制約なし", "schema": "生成時にJSON Schema制約"}
    lines = ["| 4B・画像のみ | 形式エラー | 全件正解率 | 検出率 | 誤検知率 | 応答中央値（秒） | 最大（秒） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in flat:
        lines.append(f"| {labels[row['variant']]} | {row['format_errors']}/{row['n']}（{row['format_error_rate']:.1%}） | "
                     f"{row['accuracy']:.1%} | {row['recall']:.1%} | {row['fpr']:.1%} | "
                     f"{row['median_seconds']:.2f} | {row['max_seconds']:.2f} |")
    text = "\n".join(lines) + "\n"
    (target / "table.md").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "evaluation"))
    evaluate(parser.parse_args().phase)
