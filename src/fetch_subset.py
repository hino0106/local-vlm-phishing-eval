"""Fetch a fixed, domain-diverse subset of Zenodo ZIP members by byte range."""

import argparse
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from zipfile import ZipFile

from src.archive import INDEX, INDEX_RANGES, MEMBERS, ZipFragments
from src.common import config
from src.fetch import fetch_range
from src.prepare import DOMAIN, LABELS, source_zenodo, url_parts


def fragments_candidates(archive, quality, n):
    settings = config()
    candidates = list(source_zenodo(archive, quality))
    random.Random(settings["seed"]).shuffle(candidates)
    budgets = Counter()
    domains = defaultdict(set)
    maximum = int((n + settings["pilot_per_class"]) * 1.50) + 4
    selected = []
    for url, label, member in candidates:
        _, host, _ = url_parts(url)
        domain = DOMAIN(host).top_domain_under_public_suffix or host
        if budgets[label] >= maximum or domain in domains[label]:
            continue
        domains[label].add(domain)
        budgets[label] += 1
        selected.append((url, label, member))
    quality.update({f"archive_range_candidates_{label}": budgets[label] for label in LABELS})
    return selected


def fetch(n):
    INDEX.mkdir(parents=True, exist_ok=True)
    MEMBERS.mkdir(parents=True, exist_ok=True)
    for start, end in INDEX_RANGES:
        fetch_range(INDEX, start, end)
    with ZipFragments() as fragments, ZipFile(fragments) as archive:
        quality = Counter()
        candidates = fragments_candidates(archive, quality, n)
        offsets = sorted({m.header_offset for m in archive.infolist()} | {archive.start_dir})
        ends = dict(zip(offsets, (b - 1 for b in offsets[1:])))
        print(dict(quality), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_range, MEMBERS, member.header_offset, ends[member.header_offset])
                   for _, _, member in candidates]
        failures = 0
        for index, result in enumerate(as_completed(futures), 1):
            if result.exception() is not None:
                failures += 1
            if index % 10 == 0 or index == len(futures):
                print(f"Zenodo members {index}/{len(futures)}, failed={failures}", flush=True)
    if failures:
        raise RuntimeError(f"{failures} archive members could not be fetched. Rerun to download missing fragments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, required=True)
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class must be positive")
    fetch(args.per_class)
