"""Compare a lexical URL logistic-regression baseline to the offline VLM."""

import argparse
import csv
import io
import random
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np

from src.archive import ZipFragments
from src.common import config, read_json, run_path, write_json
from src.evaluate import OUTPUT, TRUTH, scores
from src.fetch import ARCHIVE, verify_archive
from src.prepare import DOMAIN, URL_TABLE, url_parts


def features(url):
    parsed = urlsplit(url if "://" in url else "https://" + url)
    host = parsed.hostname
    return [np.log1p(len(url)), np.log1p(len(host)), np.log1p(len(parsed.path)),
            np.log1p(len(parsed.query)), host.count("."), min(host.count("-"), 10),
            sum(ch.isdigit() for ch in host) / len(host),
            min(parsed.path.count("/"), 10), float("%" in url), float(bool(parsed.query)),
            float(bool(re.fullmatch(r"[\d.]+", host) or ":" in host))]


def has_non_root_path(url):
    parsed = urlsplit(url if "://" in url else "https://" + url)
    return bool(parsed.path and parsed.path != "/")


def training_data(archive, excluded, seed, per_label):
    data, labels = [], []
    counts = Counter()
    domains = set(excluded)
    with archive.open(URL_TABLE) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    random.Random(seed).shuffle(rows)
    for row in rows:
        label = row["label"]
        if label not in TRUTH or counts[label] >= per_label:
            continue
        try:
            url, host, _ = url_parts(row["url"])
        except ValueError:
            continue
        domain = DOMAIN(host).top_domain_under_public_suffix or host
        if domain in domains:
            continue
        data.append(features(url))
        labels.append(label == "phishing")
        domains.add(domain)
        counts[label] += 1
        if all(counts[label] >= per_label for label in TRUTH):
            break
    return np.array(data), np.array(labels, dtype=float), counts


def fit_logistic(x, y, regularization=.01, steps=250):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    scaled = np.column_stack((np.ones(len(x)), (x - mean) / std))
    weights = np.zeros(scaled.shape[1])
    for _ in range(steps):
        probability = 1 / (1 + np.exp(-np.clip(scaled @ weights, -60, 60)))
        penalty = regularization * np.r_[0., weights[1:]]
        weights -= .2 * (scaled.T @ (probability - y) / len(y) + penalty)
    return mean, std, weights


def logistic_label(values, fitted):
    mean, std, weights = fitted
    scaled = np.r_[1., (values - mean) / std]
    return "phishing" if scaled @ weights >= 0 else "legitimate"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Use a verified complete local ZIP")
    args = parser.parse_args()
    settings = config()
    evaluation = read_json(run_path("data", "manifests", "evaluation-private.json"))
    pilot = read_json(run_path("data", "manifests", "pilot-private.json"))
    excluded = {row["domain"] for row in evaluation + pilot}
    if args.archive:
        verify_archive(args.archive)
    source = args.archive or (ARCHIVE if ARCHIVE.exists() else ZipFragments())
    with ZipFile(source) as archive:
        x, y, counts = training_data(archive, excluded, settings["seed"], 5000)
    if set(counts) != set(TRUTH):
        raise ValueError("Both training classes are required")
    fitted = fit_logistic(x, y)
    matrix = {label: dict.fromkeys(OUTPUT, 0) for label in TRUTH}
    path_only = {label: dict.fromkeys(OUTPUT, 0) for label in TRUTH}
    for row in evaluation:
        predicted = logistic_label(features(row["url"]), fitted)
        matrix[row["label"]][predicted] += 1
        path_label = "phishing" if has_non_root_path(row["url"]) else "legitimate"
        path_only[row["label"]][path_label] += 1
    result = {"model": "URL logistic regression", "training_counts": dict(counts),
              "evaluation_domains_excluded_from_training": len(excluded),
              "seed": settings["seed"], "l2": .01, "steps": 250,
              "matrix": matrix, "all": scores(matrix, False),
              "path_only_diagnostic": {"matrix": path_only, "all": scores(path_only, False)}}
    write_json(run_path("results", "metrics", "evaluation", "baseline.json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
