"""Compare URL detectors after balancing URL length and the root path."""

import argparse
import csv
import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np

from src.baseline import features, fit_logistic, logistic_label, training_data
from src.common import fingerprint, read_json, run_path, write_json
from src.evaluate import OUTPUT, TRUTH, collect, exact_mcnemar, scores
from src.fetch import verify_archive

COHORT_NAMES = {"full": "本評価", "matched_depth_length": "ルート・URL長一致",
                "matched_path_length": "ルート表記・URL長一致"}
FEATURES_WITHOUT_SIZES = [4, 5, 6, 8, 10]
MODEL_NAMES = {
    "url_logistic": "URL字句モデル（11特徴）",
    "url_logistic_without_lengths_paths_queries": "URL字句モデル（長さ・パス・クエリ特徴を除外）",
    "path_depth_rule": "ルート以外をフィッシングとするルール",
    "path_present_rule": "パスが空でなければフィッシングとするルール",
    "27b_url_three_way": "27B・URL・三択",
    "27b_url_binary": "27B・URL・二択",
    "27b_url_binary_thinking": "27B・URL・二択・思考オン",
    "27b_url_image_three_way": "27B・URL＋画像・三択",
}


def match_root_urls(rows, seed, same_root_spelling):
    order = list(rows)
    random.Random(seed).shuffle(order)
    candidates = defaultdict(lambda: {label: [] for label in TRUTH})
    for row in order:
        url = row["url"]
        parsed = urlsplit(url if "://" in url else "https://" + url)
        if parsed.path in ("", "/") and not parsed.query:
            key = (len(url), parsed.path if same_root_spelling else None)
            candidates[key][row["label"]].append(row)
    matched = []
    for group in candidates.values():
        for pair in zip(group["legitimate"], group["phishing"]):
            matched.extend(pair)
    return matched


def summarize_predictions(truth, predictions):
    matrix = {label: dict.fromkeys(OUTPUT, 0) for label in TRUTH}
    for id_, label in truth.items():
        matrix[label][predictions[id_]] += 1
    return {"all": scores(matrix, False), "matrix": matrix}


def evaluate(archive_path):
    summary = read_json(run_path("data", "processed", "evaluation-summary.json"))
    rows = read_json(run_path("data", "manifests", "evaluation-private.json"))
    pilot = read_json(run_path("data", "manifests", "pilot-private.json"))
    if fingerprint(rows) != summary["selection_sha256"]:
        raise ValueError("Evaluation manifest differs from the frozen cohort")
    exclusions = {row["domain"] for row in rows + pilot}
    original = read_json(run_path("results", "metrics", "evaluation", "baseline.json"))
    seed = original["seed"]
    cohorts = {
        "full": rows,
        "matched_depth_length": match_root_urls(rows, seed, same_root_spelling=False),
        "matched_path_length": match_root_urls(rows, seed, same_root_spelling=True),
    }
    depth_ids = {row["id"] for row in cohorts["matched_depth_length"]}
    overlap = Counter(row["label"] for row in cohorts["matched_path_length"] if row["id"] in depth_ids)
    verify_archive(archive_path)
    with ZipFile(archive_path) as archive:
        x, y, counts = training_data(archive, exclusions, seed, 5000)
    if dict(counts) != original["training_counts"] or len(exclusions) != original["evaluation_domains_excluded_from_training"]:
        raise ValueError("Baseline training counts differ from the original evaluation")
    fitted = fit_logistic(x, y, original["l2"], original["steps"])
    reduced = fit_logistic(x[:, FEATURES_WITHOUT_SIZES], y, original["l2"], original["steps"])
    predictions = {name: {} for name in ("url_logistic", "url_logistic_without_lengths_paths_queries",
                                         "path_depth_rule", "path_present_rule")}
    for row in rows:
        id_, url = row["id"], row["url"]
        values = np.array(features(url))
        path = urlsplit(url if "://" in url else "https://" + url).path
        predictions["url_logistic"][id_] = logistic_label(values, fitted)
        predictions["url_logistic_without_lengths_paths_queries"][id_] = logistic_label(values[FEATURES_WITHOUT_SIZES], reduced)
        predictions["path_depth_rule"][id_] = "phishing" if path not in ("", "/") else "legitimate"
        predictions["path_present_rule"][id_] = "phishing" if path else "legitimate"
    prediction_root = run_path("results", "predictions")
    sources = {
        "27b_url_three_way": (prediction_root / "evaluation-27b-cuda.sqlite", "url"),
        "27b_url_binary": (prediction_root / "url-followup" / "evaluation-binary.sqlite", "url"),
        "27b_url_binary_thinking": (prediction_root / "url-followup" / "evaluation-binary-thinking.sqlite", "url"),
        "27b_url_image_three_way": (prediction_root / "evaluation-27b-cuda.sqlite", "both"),
    }
    results, flat = {}, []
    for name, cohort in cohorts.items():
        truth = {row["id"]: row["label"] for row in cohort}
        metrics = {name: summarize_predictions(truth, predicted) for name, predicted in predictions.items()}
        reduced_key = "url_logistic_without_lengths_paths_queries"
        reduced_correct = {id_ for id_, label in truth.items() if predictions[reduced_key][id_] == label}
        vlm_correct = {}
        for label, (source, condition) in sources.items():
            with closing(sqlite3.connect(source.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
                identity = json.loads(db.execute("select value from metadata where key='identity'").fetchone()[0])
                if identity["dataset_sha256"] != fingerprint(summary):
                    raise ValueError(f"Source cohort differs for {label}")
                result, _, vlm_correct[label] = collect(db, truth, condition, identity["settings"]["max_new_tokens"])
            if result["completed"] != len(truth) or result["counts"]["runtime_error"]:
                raise ValueError(f"Predictions are incomplete for {label}")
            metrics[label] = {"all": result["all"], "matrix": result["matrix"]}
        results[name] = {"class_counts": dict(Counter(truth.values())), "cohort_sha256": fingerprint(sorted(truth)),
                         "metrics": metrics, "reduced_vs_27b_binary_accuracy_mcnemar": exact_mcnemar(
                             reduced_correct, vlm_correct["27b_url_binary"])}
        for model, result in metrics.items():
            values = result["all"]
            matrix = result["matrix"]
            correct = sum(matrix[k][k] for k in TRUTH)
            flat.append({"cohort": name, "detector": model, "n": len(truth), "correct": correct,
                         "accuracy": values["accuracy"], "recall": values["recall"], "fpr": values["fpr"],
                         "true_positive": matrix["phishing"]["phishing"], "false_positive": matrix["legitimate"]["phishing"]})
    if results["full"]["metrics"]["url_logistic"]["matrix"] != original["matrix"]:
        raise ValueError("Baseline predictions differ from the original evaluation")

    target = run_path("results", "metrics", "controlled-urls")
    write_json(target / "metrics.json", {"training_counts": dict(counts), "excluded_domains": len(exclusions),
                                        "seed": seed, "matched_overlap_by_class": dict(overlap), "cohorts": results})
    with (target / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    lines = ["| 対象 | 判定方法 | 正解 | 全件正解率 | 検出率 | 誤検知率 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in flat:
        lines.append(f"| {COHORT_NAMES[row['cohort']]} | {MODEL_NAMES[row['detector']]} | {row['correct']}/{row['n']} | "
                     f"{row['accuracy']:.1%} | {row['recall']:.1%} | {row['fpr']:.1%} |")
    table = "\n".join(lines) + "\n"
    (target / "table.md").write_text(table, encoding="utf-8")
    print(table, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    evaluate(parser.parse_args().archive)


if __name__ == "__main__":
    main()
