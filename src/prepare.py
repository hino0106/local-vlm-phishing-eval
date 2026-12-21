"""Build fixed, private evaluation manifests from archived images only."""

import argparse
import csv
import hashlib
import io
import random
import re
import statistics
import warnings
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from zipfile import ZipFile

import tldextract
from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

from src.common import config, fingerprint, read_json, run_path, write_json
from src.fetch import ARCHIVE, ARCHIVE_MD5, verify_archive
from src.fetch_shopping import PREFIXES, ROOT, TREE_ID

LABELS = ("legitimate", "phishing")
URL_TABLE = "Phishing dataset/url/merged_features_final.csv"
DOMAIN = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
Image.MAX_IMAGE_PIXELS = 60_000_000
warnings.filterwarnings("error", category=Image.DecompressionBombWarning)


def url_parts(value):
    value = value.strip()
    if not value or len(value) > 4096 or any(c.isspace() for c in value):
        raise ValueError("Invalid URL field")
    parsed = urlsplit(value if "://" in value else "https://" + value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Unexpected URL value")
    host = parsed.hostname.rstrip(".").lower()
    return value, host, (host, parsed.port, parsed.path or "/", parsed.query)


def field(headers, choices):
    options = {h.strip().lower(): h for h in headers}
    match = [options[h] for h in choices if h in options]
    if len(match) != 1:
        raise ValueError("URL table schema differs from the supported fields")
    return match[0]


def source_zenodo(archive, quality):
    with archive.open(URL_TABLE) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream, delimiter=";")
        url_field = field(table.fieldnames, ("url", "website_url", "domain_url", "website"))
        target_field = field(table.fieldnames, ("label", "class", "target", "is_phishing", "status", "type", "result"))
        by_name = defaultdict(dict)
        for row in table:
            quality["csv_rows"] += 1
            try:
                url, host, normalized = url_parts(row[url_field])
            except (ValueError, TypeError, AttributeError):
                quality["invalid_csv_url"] += 1
                continue
            csv_label = row[target_field].strip().lower()
            unqualified = re.sub(r"^https?://", "", url, flags=re.I)
            names = {host, re.sub(r'[/:?&=<>\\|*" ]', "_", unqualified)[:100]}
            # Phishing filenames usually retain a sanitized URL path. A bare
            # hostname only matches a root URL for this class.
            if csv_label == "phishing" and normalized[2:] != ("/", ""):
                names.discard(host)
            for name in names:
                labels = by_name[name.casefold()].setdefault(url, set())
                labels.add(csv_label)

    records = []
    cross_tab = defaultdict(Counter)
    for member in archive.infolist():
        parts = PurePosixPath(member.filename).parts
        if len(parts) != 4 or parts[:2] != ("Phishing dataset", "image") or not parts[3].lower().endswith(".png"):
            continue
        label = parts[2].lower()
        if label not in LABELS:
            quality["unexpected_image_class"] += 1
            continue
        quality[f"archive_{label}"] += 1
        _, separator, named_host = PurePosixPath(parts[3]).stem.partition("_")
        if not separator:
            quality["unrecognized_image_name"] += 1
            continue
        urls = by_name.get(named_host.casefold().rstrip("."), {})
        if len(urls) != 1 or len(next(iter(urls.values()), ())) != 1:
            quality["missing_or_ambiguous_url_match"] += 1
            continue
        url, csv_labels = next(iter(urls.items()))
        csv_label = next(iter(csv_labels))
        cross_tab[label][csv_label] += 1
        records.append((url, label, member, csv_label))
    if set(cross_tab) != set(LABELS):
        raise ValueError("Could not match the CSV and archived image hosts in both classes")
    mapping = {label: table.most_common(1)[0][0] for label, table in cross_tab.items()}
    if len(set(mapping.values())) != 2 or any(table[mapping[label]] / table.total() < .95
                                               for label, table in cross_tab.items()):
        raise ValueError("URL table labels and screenshot classes do not agree")
    for url, label, member, csv_label in records:
        if csv_label != mapping[label]:
            quality["csv_label_conflict"] += 1
            continue
        yield url, label, member


def source_shopping(quality):
    for prefix, label in zip(PREFIXES, LABELS, strict=True):
        folder = ROOT / prefix
        by_host = defaultdict(set)
        for line in (folder / "groundtruth_url.txt").read_text(encoding="utf-8-sig").splitlines():
            try:
                url, host, _ = url_parts(line)
            except ValueError:
                continue
            by_host[host].add(url)
        for path in sorted((folder / "sample_screenshot").glob("*.png")):
            quality[f"archive_{label}"] += 1
            match = by_host.get(path.stem.lower().rstrip("."), set())
            if not match and not path.stem.startswith("www."):
                match = by_host.get("www." + path.stem.lower(), set())
            if len(match) != 1:
                quality["missing_or_ambiguous_url_match"] += 1
                continue
            yield next(iter(match)), label, path


def image_properties(stream, edge):
    with Image.open(stream, formats=("PNG",)) as image:
        if image.width < 128 or image.height < 128:
            raise ValueError("Screenshot too small")
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    grey = image.convert("L")
    if ImageStat.Stat(grey).stddev[0] < 4:
        raise ValueError("Near-uniform image")
    small = grey.resize((9, 8), Image.Resampling.LANCZOS)
    p = list(small.get_flattened_data())
    dhash = sum((p[i] > p[i + 1]) << (i - i // 9) for i in range(71) if i % 9 != 8)
    content = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    return image, dhash, content


def select(records, image_reader, quality, n, source, pilot, split_pilot, settings, exclude_domains=()):
    rng = random.Random(settings["seed"])
    records = list(records)
    rng.shuffle(records)
    by_class = defaultdict(list)
    url_labels = defaultdict(set)
    for url, label, member in records:
        normalized = url_parts(url)[2]
        url_labels[normalized].add(label)
        by_class[label].append((url, member))
    selected = {label: [] for label in LABELS}
    names, domains, images, visual_hashes = set(), set(exclude_domains), set(), []
    image_root = run_path("data", "processed", "images")
    image_root.mkdir(parents=True, exist_ok=True)

    def next_sample(label):
        while by_class[label]:
            url, member = by_class[label].pop()
            _, host, normalized = url_parts(url)
            domain = DOMAIN(host).top_domain_under_public_suffix or host
            if len(url_labels[normalized]) > 1:
                quality["conflicting_url"] += 1
                continue
            if domain in exclude_domains:
                quality["excluded_previous_domain"] += 1
                continue
            if normalized in names or domain in domains:
                quality["repeated_url_or_domain"] += 1
                continue
            try:
                with image_reader(member) as stream:
                    image, dhash, content = image_properties(stream, settings["image_edge"])
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError,
                    Image.DecompressionBombWarning):
                quality["damaged_or_blank_image"] += 1
                continue
            if content in images:
                quality["same_image"] += 1
                continue
            if any((dhash ^ other).bit_count() <= settings["near_duplicate_hamming"] for other in visual_hashes):
                quality["near_duplicate_image"] += 1
                continue
            names.add(normalized)
            domains.add(domain)
            images.add(content)
            visual_hashes.append(dhash)
            id_ = hashlib.sha256(f"{source}\0{url}\0{content}".encode()).hexdigest()[:24]
            image.save(image_root / f"{id_}.png", format="PNG")
            selected[label].append({"id": id_, "url": url, "label": label,
                                    "host": host, "domain": domain, "image_sha256": content})
            return True
        return False

    for _ in range(n + pilot):
        if not all(next_sample(label) for label in LABELS):
            break
    balanced = min(map(len, selected.values()))
    if balanced <= pilot:
        raise ValueError("Too few matched screenshots in both classes")
    phases = {"shopping": [entry for rows in selected.values() for entry in rows[:balanced]]}
    if split_pilot:
        phases = {
            "pilot": [entry for rows in selected.values() for entry in rows[:pilot]],
            "evaluation": [entry for rows in selected.values() for entry in rows[pilot:balanced]],
        }
    for phase, samples in phases.items():
        rng.shuffle(samples)
        inputs = [{"id": row["id"], "url": row["url"]} for row in samples]
        labels = [{"id": row["id"], "label": row["label"]} for row in samples]
        write_json(run_path("data", "processed", f"{phase}-inputs.json"), inputs)
        write_json(run_path("data", "manifests", f"{phase}-labels.json"), labels)
        write_json(run_path("data", "manifests", f"{phase}-private.json"), samples)
        summary = {
            "phase": phase, "source": source, "config": settings, "selection_sha256": fingerprint(samples),
            "labels_sha256": fingerprint(labels), "per_class": dict(Counter(row["label"] for row in samples)),
            "url_length_median": {
                label: statistics.median(len(row["url"]) for row in samples if row["label"] == label)
                for label in LABELS
            },
            "quality": dict(quality),
        }
        write_json(run_path("data", "processed", f"{phase}-summary.json"), summary)
        print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("zenodo", "shopping"), default="zenodo")
    parser.add_argument("--per-class", type=int)
    parser.add_argument("--fragments", action="store_true")
    parser.add_argument("--archive", type=Path, help="Use a verified local Zenodo ZIP")
    parser.add_argument("--exclude-previous", action="store_true", help="Exclude domains in the original pilot and evaluation")
    args = parser.parse_args()
    settings = config()
    n = args.per_class if args.per_class is not None else settings["max_per_class"]
    if n < 1:
        parser.error("--per-class must be positive")
    if args.archive and (args.fragments or args.source != "zenodo"):
        parser.error("--archive requires the complete Zenodo source")
    if args.exclude_previous and (args.source != "zenodo" or run_path("data") == Path("data")):
        parser.error("--exclude-previous requires a separate named Zenodo run")
    exclude = set()
    if args.exclude_previous:
        for phase in ("pilot", "evaluation"):
            previous = read_json(Path("data/manifests") / f"{phase}-private.json")
            exclude.update(row["domain"] for row in previous)
    quality = Counter()
    if args.source == "shopping":
        select(source_shopping(quality), lambda path: path.open("rb"), quality, n, TREE_ID, 0, False, settings)
    elif args.fragments:
        from src.archive import ZipFragments
        from src.fetch_subset import fragments_candidates

        with ZipFragments() as fragments, ZipFile(fragments) as archive:
            candidates = fragments_candidates(archive, quality, n)
            if any(member.header_offset not in fragments.regions for _, _, member in candidates):
                raise ValueError("Download every planned ZIP member before pre-processing")
            select(candidates, archive.open, quality, n,
                   f"zenodo:23477065:verified-zip-members:{ARCHIVE_MD5}", settings["pilot_per_class"], True, settings)
    else:
        path = args.archive or ARCHIVE
        if args.archive:
            verify_archive(path)
            quality["previous_domains_excluded"] = len(exclude)
        with ZipFile(path) as archive:
            select(source_zenodo(archive, quality), archive.open, quality, n, ARCHIVE_MD5,
                   settings["pilot_per_class"], True, settings, exclude)


if __name__ == "__main__":
    main()
