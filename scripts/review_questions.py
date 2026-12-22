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


def passage_texts() -> dict[str, str]:
    """"<doc>#<§ Abs.>" -> text of all its chunks."""
    passages: dict[str, str] = {}
    for chunk in map(json.loads, CHUNKS.read_text(encoding="utf-8").splitlines()):
        key = f"{chunk['doc']}#{chunk['ref']}"
        passages[key] = f"{passages[key]}\n\n{chunk['text']}" if key in passages else chunk["text"]
    return passages


def question_errors(q: dict, programmes: set[str], passages: dict[str, str]) -> list[str]:
    """What is wrong with one question."""
    errors = []
    if q["lang"] not in LANGS or q["type"] not in TYPES or q["programme"] not in programmes or q["split"] not in SPLITS:
        errors.append(f"{q['id']}: bad lang/type/programme/split")
    if (q["type"] == "unanswerable") != (not q["gold"]):
        errors.append(f"{q['id']}: unanswerable questions (and only those) must have empty gold")
    if q.get("gold_alt") and (not q["gold"] or set(q["gold"]) & set(q["gold_alt"])):
        errors.append(f"{q['id']}: gold_alt needs a non-empty gold and must not repeat it")
    gold_ids = q["gold"] + q.get("gold_alt", [])
    return errors + [f"{q['id']}: unknown gold id {gold!r}" for gold in gold_ids if gold not in passages]


def render(q: dict, passages: dict[str, str]) -> list[str]:
    """Markdown lines for one question, with its passages folded in."""
    lines = [f"## {q['id']} · {q['lang']} · {q['type']} · {q['programme']}\n",
             f"**Q:** {q['question']}\n\n**A:** {q['answer']}\n"]
    for gold in q["gold"] + q.get("gold_alt", []):
        label = gold if gold in q["gold"] else f"{gold} (alternative)"
        lines.append(f"<details><summary>{label}</summary>\n\n{passages[gold]}\n\n</details>\n")
    return [*lines, "Decision: [ ] keep  [ ] fix  [ ] drop\n"]


def main() -> None:
    """Stop with a list of all errors, or write the review file and print how the questions are distributed."""
    path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "eval/questions_draft.jsonl")
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passages = passage_texts()
    with (ROOT / "metadata.csv").open(encoding="utf-8") as f:
        programmes = {row["programme"] for row in csv.DictReader(f)}

    errors = [error for q in questions for error in question_errors(q, programmes, passages)]
    errors += [f"duplicate id {i}" for i, count in Counter(q["id"] for q in questions).items() if count > 1]
    if errors:
        sys.exit("\n".join(errors))

    lines = [f"# Eval review: {path.name}\n", "Mark each question keep / fix / drop.\n"]
    for q in questions:
        lines += render(q, passages)
    OUT.write_text("\n".join(lines), encoding="utf-8")

    print(f"{len(questions)} questions OK -> {OUT.relative_to(ROOT)}")
    for field in ("lang", "type", "programme", "split"):
        print(f"  {field}: {dict(Counter(q[field] for q in questions))}")


if __name__ == "__main__":
    main()
