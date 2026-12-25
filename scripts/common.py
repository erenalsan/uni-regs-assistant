"""Paths and file readers that the scripts and the assistant share. Needs only the Python standard library."""

import csv
import json
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METADATA = ROOT / "metadata.csv"

# made by download.py, extract.py and chunk.py, not in the repository
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CHUNKS = PROCESSED / "chunks.jsonl"
EMBEDDINGS = PROCESSED / "embeddings"  # what the search models calculated before

EVAL = ROOT / "eval"
QUESTIONS = EVAL / "questions_draft.jsonl"
PROMPTS = EVAL / "prompts.jsonl"
VARIANTS = EVAL / "variants"


def read_metadata() -> list[dict]:
    """One dict per document of metadata.csv."""
    with METADATA.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict]:
    """One dict per line of the file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """One line per dict; replaces the file."""
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
