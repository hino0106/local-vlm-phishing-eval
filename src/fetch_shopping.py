"""Download the archived Japanese shopping screenshots from ScamFerret."""

import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path
from urllib.parse import quote

ROOT = Path("data/raw/scamferret")
TREE = ROOT / "tree.json"
TREE_ID = "8cf8dc631edafe584141e2f95f0c0f51855fb7bc"
REPO = "https://raw.githubusercontent.com/ScamFerret/artifact/master/"
PREFIXES = tuple(
    f"dataset/{category}/online_shopping_japanese/"
    for category in ("legitimate_websites", "scam_websites")
)


def curl(url, output):
    subprocess.run(["curl.exe", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                    "--retry", "2", "--connect-timeout", "20", "--max-time", "240",
                    "--output", str(output), url], check=True, stderr=subprocess.PIPE)


def download(entry):
    source = entry["path"]
    target = ROOT / source
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    if target.exists() and blob_digest(target) == entry["sha"]:
        return
    curl(REPO + quote(source, safe="/"), partial)
    if blob_digest(partial) != entry["sha"]:
        raise ValueError("ScamFerret blob does not match the pinned tree")
    partial.replace(target)


def blob_digest(path):
    hasher = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    existing = Path("data/raw/scamferret-tree.json")
    if not TREE.exists():
        if existing.exists():
            TREE.write_bytes(existing.read_bytes())
        else:
            curl(f"https://api.github.com/repos/ScamFerret/artifact/git/trees/{TREE_ID}?recursive=1", TREE)
    tree = json.loads(TREE.read_text(encoding="utf-8-sig"))
    if tree["sha"] != TREE_ID or tree["truncated"]:
        raise ValueError("ScamFerret tree is not the expected complete snapshot")
    candidates = [entry for entry in tree["tree"] if entry["path"].startswith(PREFIXES)
                  and (entry["path"].endswith("/groundtruth_url.txt")
                       or "/sample_screenshot/" in entry["path"] and entry["path"].endswith(".png"))]
    if len(candidates) != 42:
        raise ValueError("Unexpected ScamFerret file inventory")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(download, entry) for entry in candidates]
        failures = 0
        for index, result in enumerate(concurrent.futures.as_completed(futures), 1):
            if result.exception() is not None:
                failures += 1
            if index % 10 == 0 or index == len(futures):
                print(f"ScamFerret {index}/{len(futures)}, failed={failures}", flush=True)
    if failures:
        raise RuntimeError(f"{failures} ScamFerret files could not be verified")


if __name__ == "__main__":
    fetch()
