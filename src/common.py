"""Shared helpers: config, paths, small IO utilities."""
from __future__ import annotations

import hashlib
import re
import unicodedata
import json
import logging
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("cca")


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def out_dir(cfg: dict, *parts: str) -> Path:
    p = ROOT / cfg["paths"]["outputs"].strip("/")
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p


def text_norm(text: str) -> str:
    """Letters and digits only, lower-cased, Unicode-normalised: robust to line breaks, curly quotes,
    currency symbols or other characters that an Excel conversion may change."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"[^a-z0-9]+", "", t)


def text_key(text: str) -> str:
    """Stable key for joining the same conversation across files (SHA1 of the normalised text)."""
    return hashlib.sha1(text_norm(text).encode("utf-8")).hexdigest()[:16]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_name(s: str) -> str:
    return s.replace(":", "_").replace("/", "_")
