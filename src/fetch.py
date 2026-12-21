"""Fetch only the official dataset archive and official Qwen artifacts."""

import argparse
import hashlib
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARCHIVE = Path("data/raw/zenodo-23477065.zip")
ARCHIVE_URL = "https://zenodo.org/api/records/23477065/files/Phishing%20dataset%20V2.0.zip/content"
ARCHIVE_MD5 = "6177616951de95ee82a3aa30f4970ada"
ARCHIVE_SIZE = 4_476_190_126
MODELS = {"4b": "Qwen/Qwen3.5-4B", "9b": "Qwen/Qwen3.5-9B", "27b": "Qwen/Qwen3.8-27B"}
MODEL_REVISIONS = {
    "4b": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "9b": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "27b": "04022f64f79dd60cc01a1916a0021683f6bf5a06",
}
GGUF_REPO = "ggml-org/Qwen3.8-27B-GGUF"
GGUF_MODEL = "Qwen3.8-27B-Q4_K_M.gguf"
GGUF_VISION = "mmproj-Qwen3.8-27B-BF16.gguf"


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def verify_archive(path):
    if path.stat().st_size != ARCHIVE_SIZE or digest(path, "md5") != ARCHIVE_MD5:
        raise ValueError("Dataset archive does not match the publisher's size and MD5")


def fetch_range(directory, start, end):
    output = directory / f"{start:010d}.part"
    if output.exists() and output.stat().st_size == end - start + 1:
        return output
    temporary = output.with_suffix(".tmp")
    code = subprocess.run(
        ["curl.exe" if os.name == "nt" else "curl", "--fail", "--silent", "--show-error",
         "--location", "--proto", "=https", "--proto-redir", "=https", "--retry", "3",
         "--connect-timeout", "20", "--speed-time", "30", "--speed-limit", "1000",
         "--max-filesize", str(end - start + 1), "--range", f"{start}-{end}",
         "--write-out", "%{http_code}", "--output", str(temporary), ARCHIVE_URL],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout
    if code != "206" or temporary.stat().st_size != end - start + 1:
        raise ValueError(f"Invalid ZIP range {start}-{end}")
    temporary.replace(output)
    return output


def fetch_data():
    import shutil

    if ARCHIVE.exists():
        if ARCHIVE.stat().st_size != ARCHIVE_SIZE or digest(ARCHIVE, "md5") != ARCHIVE_MD5:
            raise ValueError("Existing dataset fails publisher checksum")
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    partial = ARCHIVE.with_suffix(".assembling")
    chunks = ARCHIVE.parent / "zenodo-ranges"
    chunks.mkdir(exist_ok=True)
    step = 80 * 1024**2
    ranges = [(start, min(start + step, ARCHIVE_SIZE) - 1) for start in range(0, ARCHIVE_SIZE, step)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = list(pool.map(lambda bounds: fetch_range(chunks, *bounds), ranges))
    with partial.open("wb") as dst:
        for part in parts:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, length=1024**2)
    if partial.stat().st_size != ARCHIVE_SIZE or digest(partial, "md5") != ARCHIVE_MD5:
        raise ValueError("Downloaded dataset fails publisher checksum")
    partial.replace(ARCHIVE)
    for part in parts:
        part.unlink()


def fetch_model(size):
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import snapshot_download

    path = Path("data/models") / size
    path.mkdir(parents=True, exist_ok=True)
    revision_file = path / "revision.txt"
    repo = GGUF_REPO if size == "27b" else MODELS[size]
    revision = MODEL_REVISIONS[size]
    if revision_file.exists() and revision_file.read_text(encoding="utf-8").strip() != revision:
        raise ValueError("The model directory contains a different pinned revision")
    patterns = ([GGUF_MODEL, GGUF_VISION, "README.md", ".src_sha"] if size == "27b" else
                ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "LICENSE", "README.md"])
    snapshot_download(
        repo, revision=revision, local_dir=path, token=False,
        allow_patterns=patterns,
        max_workers=4,
    )
    revision_file.write_text(revision + "\n", encoding="utf-8")
    print(f"{repo} @ {revision}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("dataset", *MODELS))
    target = parser.parse_args().target
    fetch_data() if target == "dataset" else fetch_model(target)


if __name__ == "__main__":
    main()
