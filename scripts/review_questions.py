"""Validate an eval question file and render it for manual review.

Usage (from the project root): python scripts/review_questions.py [eval/questions_draft.jsonl]
"gold" lists the chunks an answer needs; optional "gold_alt" lists chunks that alone answer the question too.
Checks every gold and gold_alt id exists in chunks.jsonl, then writes eval/review.md:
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
SPLITS = {"dev", "test"}  # tune on dev, report test


def main() -> None:
    path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "eval/questions_draft.jsonl")
    passages: dict[str, str] = {}  # "<doc>#<§ Abs.>" -> text of all its chunks
    for c in map(json.loads, CHUNKS.read_text(encoding="utf-8").splitlines()):
        key = f"{c['doc']}#{c['ref']}"
        passages[key] = f"{passages[key]}\n\n{c['text']}" if key in passages else c["text"]
    with (ROOT / "metadata.csv").open(encoding="utf-8") as f:
        programmes = {r["programme"] for r in csv.DictReader(f)}
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    errors = []
    for q in questions:
        if q["lang"] not in LANGS or q["type"] not in TYPES or q["programme"] not in programmes \
                or q["split"] not in SPLITS:
            errors.append(f"{q['id']}: bad lang/type/programme/split")
        if (q["type"] == "unanswerable") != (not q["gold"]):
            errors.append(f"{q['id']}: unanswerable questions (and only those) must have empty gold")
        if q.get("gold_alt") and (not q["gold"] or set(q["gold"]) & set(q["gold_alt"])):
            errors.append(f"{q['id']}: gold_alt needs a non-empty gold and must not repeat it")
        errors += [f"{q['id']}: unknown gold id {g!r}" for g in q["gold"] + q.get("gold_alt", []) if g not in passages]
    ids = [q["id"] for q in questions]
    errors += [f"duplicate id {i}" for i, n in Counter(ids).items() if n > 1]
    if errors:
        sys.exit("\n".join(errors))

    lines = [f"# Eval review: {path.name}\n", "Mark each question keep / fix / drop.\n"]
    for q in questions:
        lines.append(f"## {q['id']} · {q['lang']} · {q['type']} · {q['programme']}\n")
        lines.append(f"**Q:** {q['question']}\n\n**A:** {q['answer']}\n")
        for g in q["gold"] + q.get("gold_alt", []):
            label = g if g in q["gold"] else f"{g} (alternative)"
            lines.append(f"<details><summary>{label}</summary>\n\n{passages[g]}\n\n</details>\n")
        lines.append("Decision: [ ] keep  [ ] fix  [ ] drop\n")
    OUT.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(questions)} questions OK -> {OUT.relative_to(ROOT)}")
    for field in ("lang", "type", "programme", "split"):
        print(f"  {field}: {dict(Counter(q[field] for q in questions))}")


if __name__ == "__main__":
    main()
