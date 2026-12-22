"""Validate an eval question file and render it for manual review.

Usage (from the project root): python scripts/review_questions.py [eval/questions_draft.jsonl]
Checks every gold id exists in chunks.jsonl, then writes eval/review.md:
each question with its expected answer and the full text of its gold chunks.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
OUT = ROOT / "eval" / "review.md"

TYPES = {"factual", "table", "amendment", "programme", "unanswerable"}
LANGS = {"de", "en"}


def main() -> None:
    path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "eval/questions_draft.jsonl")
    chunks = {c["id"]: c for c in map(json.loads, CHUNKS.read_text(encoding="utf-8").splitlines())}
    with (ROOT / "metadata.csv").open(encoding="utf-8") as f:
        programmes = {r["programme"] for r in csv.DictReader(f)}
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    errors = []
    for q in questions:
        if q["lang"] not in LANGS or q["type"] not in TYPES or q["programme"] not in programmes:
            errors.append(f"{q['id']}: bad lang/type/programme")
        if (q["type"] == "unanswerable") != (not q["gold"]):
            errors.append(f"{q['id']}: unanswerable questions (and only those) must have empty gold")
        errors += [f"{q['id']}: unknown gold id {g!r}" for g in q["gold"] if g not in chunks]
    ids = [q["id"] for q in questions]
    errors += [f"duplicate id {i}" for i, n in Counter(ids).items() if n > 1]
    if errors:
        sys.exit("\n".join(errors))

    lines = [f"# Eval review: {path.name}\n", "Mark each question keep / fix / drop.\n"]
    for q in questions:
        lines.append(f"## {q['id']} · {q['lang']} · {q['type']} · {q['programme']}\n")
        lines.append(f"**Q:** {q['question']}\n\n**A:** {q['answer']}\n")
        for g in q["gold"]:
            lines.append(f"<details><summary>{g}</summary>\n\n{chunks[g]['text']}\n\n</details>\n")
        lines.append("Decision: [ ] keep  [ ] fix  [ ] drop\n")
    OUT.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(questions)} questions OK -> {OUT.relative_to(ROOT)}")
    for field in ("lang", "type", "programme"):
        print(f"  {field}: {dict(Counter(q[field] for q in questions))}")


if __name__ == "__main__":
    main()
