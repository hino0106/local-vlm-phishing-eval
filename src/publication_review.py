"""Rebuild the article's outcome figures and confidence-threshold analysis."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from shutil import copyfile

from src.article_metrics import open_readonly
from src.common import fingerprint, read_json, run_path, write_json
from src.evaluate import TRUTH, exact_mcnemar, ratio, wilson
from src.figures import confidence_thresholds_figure, publication_outcomes


def read_binary_predictions(database, condition, truth, dataset_digest):
    with open_readonly(database) as db:
        identity = json.loads(db.execute("select value from metadata where key='identity'").fetchone()[0])
        if identity["dataset_sha256"] != dataset_digest or identity["allowed_labels"] != list(TRUTH):
            raise ValueError(f"Evaluation settings changed in {database.name}")
        rows = list(db.execute("select id,status,answer from predictions where condition=?", (condition,)))
    if {id_ for id_, _, _ in rows} != truth.keys():
        raise ValueError(f"Missing or mismatched predictions in {database.name}/{condition}")
    predictions = {}
    for id_, status, parsed in rows:
        if status == "format_error":
            predictions[id_] = (status, None)
            continue
        if status != "ok":
            raise ValueError(f"Unexpected status {status} in {database.name}/{condition}")
        answer = json.loads(parsed)
        predictions[id_] = (answer["prediction"], answer["confidence"])
    return predictions


def sweep_confidence(truth, predictions):
    positives = sum(label == "phishing" for label in truth.values())
    negatives = len(truth) - positives
    format_errors = sum(label == "format_error" for label, _ in predictions.values())
    rows = []
    for threshold in range(101):
        kept = {id_: label for id_, (label, confidence) in predictions.items()
                if confidence is not None and confidence >= threshold}
        tp = sum(label == "phishing" and truth[id_] == "phishing" for id_, label in kept.items())
        fp = sum(label == "phishing" and truth[id_] == "legitimate" for id_, label in kept.items())
        fn = sum(label == "legitimate" and truth[id_] == "phishing" for id_, label in kept.items())
        correct = sum(label == truth[id_] for id_, label in kept.items())
        covered = len(kept)
        rows.append({"threshold": threshold, "decided": covered, "review": len(truth) - covered,
                     "format_errors": format_errors, "confidence_hold": len(truth) - covered - format_errors,
                     "true_positive": tp, "false_positive": fp, "false_negative": fn,
                     "coverage": ratio(covered, len(truth)),
                     "recall": ratio(tp, positives), "fpr": ratio(fp, negatives),
                     "accuracy_among_decided": ratio(correct, covered)})
    return rows


def base_rate_example(row, prevalence=.01, n=10000):
    expected_tp = n * prevalence * row["recall"]
    expected_fp = n * (1 - prevalence) * row["fpr"]
    return {"threshold": row["threshold"], "n": n, "prevalence": prevalence, "true_alerts": expected_tp,
            "false_alerts": expected_fp, "precision": ratio(expected_tp, expected_tp + expected_fp)}


def evaluate(copy_to_article=False):
    labels = read_json(run_path("data", "manifests", "evaluation-labels.json"))
    summary = read_json(run_path("data", "processed", "evaluation-summary.json"))
    truth = {row["id"]: row["label"] for row in labels}
    if fingerprint(labels) != summary["labels_sha256"] or Counter(truth.values()) != dict.fromkeys(TRUTH, 350):
        raise ValueError("The article expects the frozen 700-page cohort")
    dataset_digest = fingerprint(summary)
    positive_ids = {id_ for id_, label in truth.items() if label == "phishing"}
    source = run_path("results", "predictions", "vision-followup")
    tests, curves = {}, []
    for condition in ("both", "criteria"):
        before = read_binary_predictions(source / "evaluation-binary.sqlite", condition, truth, dataset_digest)
        after = read_binary_predictions(source / "evaluation-binary-thinking.sqlite", condition, truth, dataset_digest)
        off_detected, on_detected = ({id_ for id_ in positive_ids if pred[id_][0] == "phishing"}
                                     for pred in (before, after))
        tests[condition] = {"off_detected": len(off_detected), "on_detected": len(on_detected),
                            "off_recall_ci95": wilson(len(off_detected), len(positive_ids)),
                            "on_recall_ci95": wilson(len(on_detected), len(positive_ids)),
                            "paired_detection": exact_mcnemar(off_detected, on_detected)}
        if condition == "criteria":
            curves = sweep_confidence(truth, before)

    existing = read_json(run_path("results", "metrics", "article-review", "full", "metrics.json"))
    before = existing["runs"]["27b-vision-binary"]["conditions"]["criteria"]
    baseline = curves[0]
    if (baseline["true_positive"] != before["matrix"]["phishing"]["phishing"]
            or baseline["false_positive"] != before["matrix"]["legitimate"]["phishing"]
            or baseline["false_negative"] != before["matrix"]["phishing"]["legitimate"]
            or baseline["format_errors"] != before["counts"]["format_error"]):
        raise ValueError("Confidence sweep at threshold zero differs from the saved evaluation")

    target = run_path("results", "metrics", "publication-review")
    write_json(target / "statistics.json", {"detection_tests": tests, "base_rate_example": base_rate_example(baseline),
               "base_rate_example_at_90": base_rate_example(curves[90]),
               "confidence_thresholds": {"condition": "27B URL + image + criteria, binary, thinking off",
                                         "n": len(truth), "rows": curves}})
    with (target / "confidence-thresholds.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=curves[0].keys())
        writer.writeheader()
        writer.writerows(curves)

    figures = run_path("results", "figures", "publication-review")
    figures.mkdir(parents=True, exist_ok=True)
    outcome_path = figures / "zenodo-v2-full-outcomes.png"
    confidence_path = figures / "zenodo-v2-full-confidence-thresholds.png"
    primary = read_json(run_path("results", "metrics", "evaluation", "metrics.json"))
    publication_outcomes(primary, outcome_path)
    confidence_thresholds_figure(curves, confidence_path)
    if copy_to_article:
        for figure in (outcome_path, confidence_path):
            copyfile(figure, Path("article/images") / figure.name)
    print(f"Threshold 90: {curves[90]}", flush=True)
    print(f"Paired detection results: {tests}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--article", action="store_true", help="Copy both figures into article/images")
    evaluate(parser.parse_args().article)
