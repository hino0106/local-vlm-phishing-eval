import hashlib
import json
import os
import re
from pathlib import Path


def run_path(area, *parts):
    root = Path(area)
    name = os.environ.get("PHISH_RUN_NAME")
    if name:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError("PHISH_RUN_NAME must be a short name without path separators")
        root = root / "runs" / name
    return root.joinpath(*parts)


def config():
    return read_json(Path("configs/experiment.json"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()
