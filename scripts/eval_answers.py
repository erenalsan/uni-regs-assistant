"""Evaluate saved LLM answer files produced by notebooks/compare_llms.ipynb.

Usage (from the project root):
    python scripts/eval_answers.py <answers_dir> [--split dev|test|all] [--prompts PATH] [--review PATH]
    python scripts/eval_answers.py --self-check

Default split is "dev", so tuning prompts or choosing a model does not leak the test split.
Reads every *.jsonl file in <answers_dir>, deduplicates by id (keeping the last valid line), ignores
blank or truncated trailing lines, prints a summary table, and writes a Markdown review file with
flagged answers first.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from translate import ENGLISH, GERMAN

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions_draft.jsonl"
DEFAULT_PROMPTS = ROOT / "eval" / "prompts.jsonl"
DEFAULT_REVIEW = ROOT / "eval" / "answers_review.md"

REFUSAL_RE = re.compile(r"""^[\s*_`#"']*NOT_COVERED\b""")
# "[P1, S2; P3, Satz 1]" also names sentences: only the numbers after a P are passages.
# A plain "[2]" is the number of a sentence.
CITATION_RE = re.compile(r"\[[^\]]*\bP\d[^\]]*\]")
# refusals in words, without the agreed NOT_COVERED at the start
WORDED_REFUSAL_RE = re.compile(
    r"(?:enthalten|enthält|geben|gibt|beantworten|regeln)\b[^.]{0,60}\b(?:keine|nicht)\b|nicht beantwortet werden"
    r"|\b(?:do|does) not (?:contain|specify|answer|mention|provide|state)", re.I)


def read_jsonl_lenient(path: Path) -> list[dict]:
    """Read JSONL rows, skipping blank or corrupt/truncated lines."""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "id" in obj:
            rows.append(obj)
    return rows


def load_answers(path: Path) -> dict[str, dict]:
    """Load answers from one model file, keeping the last valid row per question id."""
    return {row["id"]: row for row in read_jsonl_lenient(path)}


def is_refusal(answer: str) -> bool:
    """Whether the answer starts with NOT_COVERED (allowing light Markdown wrappers)."""
    return bool(REFUSAL_RE.match(answer))


def is_partial_not_covered(answer: str) -> bool:
    """Whether NOT_COVERED appears later in an answer that did not start with a refusal."""
    return not is_refusal(answer) and "NOT_COVERED" in answer


def cited_numbers(answer: str) -> list[int]:
    """The numbers of the passages cited as [P1], [P1, P2], [P1, S2], etc."""
    return [int(number) for group in CITATION_RE.findall(answer) for number in re.findall(r"\bP(\d+)", group)]


def is_worded_refusal(answer: str) -> bool:
    """Whether the first sentence says that the passages do not contain the answer, without the NOT_COVERED marker."""
    first_sentence = re.split(r"(?<=[.!?])\s", answer.strip(), maxsplit=1)[0]
    return not is_refusal(answer) and bool(WORDED_REFUSAL_RE.search(first_sentence))


def detect_lang(text: str) -> str | None:
    """Return 'en' or 'de' if stopwords clearly distinguish them, else None (too short or tied)."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < 4:
        return None
    en_score = sum(w in ENGLISH for w in words)
    de_score = sum(w in GERMAN for w in words)
    if en_score == de_score:
        return None
    return "en" if en_score > de_score else "de"


def refusal_flags(answerable: bool, answer: str) -> list[str]:
    """Issue tags about refusing or answering."""
    flags = []
    if answerable and (is_refusal(answer) or is_worded_refusal(answer)):
        flags.append("refused_ans")
    if is_worded_refusal(answer):
        flags.append("no_marker")
    elif not answerable and not is_refusal(answer):
        flags.append("answered_unans")
    if is_partial_not_covered(answer):
        flags.append("partial_nc")
    return flags


def answer_flags(question: dict, row: dict, passage_count: int | None) -> list[str]:
    """Return short issue tags for one model answer."""
    answer = (row.get("answer") or "").strip()
    if not answer:
        return ["empty"]
    flags = ["cut_off"] if row.get("stopped", "stop") != "stop" else []
    flags += refusal_flags(bool(question["gold"]), answer)
    if is_refusal(answer):
        return flags
    if detect_lang(answer) not in (None, question["lang"]):
        flags.append("wrong_lang")
    cites = cited_numbers(answer)
    if not cites and not is_worded_refusal(answer):
        flags.append("no_cite")
    if passage_count is not None and any(n < 1 or n > passage_count for n in cites):
        flags.append("bad_cite")
    return flags


def passage_counts_in(path: Path) -> dict[str, int]:
    """Question id -> number of passages in its prompt."""
    return {row["id"]: len(row["passages"]) for row in read_jsonl_lenient(path) if "passages" in row}


def resolve_passage_counts(answers_dir: Path, prompts_arg: str | None) -> tuple[dict[str, int] | None, str]:
    """Load id -> passage count when a matching prompts file is available."""
    if prompts_arg:
        path = Path(prompts_arg)
        if not path.exists():
            sys.exit(f"prompts file not found: {path}")
        return passage_counts_in(path), f"using {path}"
    if not DEFAULT_PROMPTS.exists():
        return None, "skipping bad_cite check: no prompts file found (pass --prompts PATH to enable)"
    # the notebook names the folder after the prompts file it used
    suffix = re.search(r"_([0-9a-f]{8})$", answers_dir.name)
    digest = hashlib.sha256(DEFAULT_PROMPTS.read_bytes()).hexdigest()[:8]
    if suffix and suffix.group(1) != digest:
        return None, f"skipping bad_cite check: {DEFAULT_PROMPTS.name} is now {digest} (pass --prompts PATH to enable)"
    return passage_counts_in(DEFAULT_PROMPTS), f"using {DEFAULT_PROMPTS} (hash {digest})"


def mean_str(values: list[bool | float]) -> str:
    """Format the mean of a list as 0.00, or '-' when empty."""
    return f"{sum(values) / len(values):.2f}" if values else "-"


def summarize_model(model: str, questions: list[dict], answers: dict[str, dict], counts: dict[str, int] | None) -> dict:
    """Compute summary metrics for one model over the chosen questions."""
    asked = [q for q in questions if q["id"] in answers]
    rows = {q["id"]: answers[q["id"]] for q in asked}
    flags = {q["id"]: answer_flags(q, rows[q["id"]], (counts or {}).get(q["id"])) for q in asked}
    given = [i for i in rows if "empty" not in flags[i] and not is_refusal(rows[i]["answer"].strip())]

    def share(flag: str, ids: list[str]) -> str:
        return mean_str([flag in flags[i] for i in ids])

    return {
        "model": model,
        "n": len(rows),
        "ref_ans": share("refused_ans", [q["id"] for q in asked if q["gold"]]),
        "ans_unans": share("answered_unans", [q["id"] for q in asked if not q["gold"]]),
        "no_mark": share("no_marker", list(rows)),
        "part_nc": share("partial_nc", given),
        "bad_lang": share("wrong_lang", given),
        "no_cite": share("no_cite", given),
        "bad_cite": share("bad_cite", given) if counts else "-",
        "empty": sum("empty" in f for f in flags.values()),
        "cut_off": sum("cut_off" in f for f in flags.values()),
        "max_tok": max((r.get("prompt_tokens", 0) for r in rows.values()), default=0),
        "sec/ans": mean_str([float(r.get("seconds", 0.0)) for r in rows.values()]),
    }


def print_table(summaries: list[dict[str, str | int]]) -> None:
    """Print a compact aligned table of per-model metrics."""
    cols = [
        ("model", 24), ("n", 4), ("ref_ans", 7), ("ans_unans", 9), ("no_mark", 7), ("part_nc", 7),
        ("bad_lang", 8), ("no_cite", 7), ("bad_cite", 8), ("empty", 5),
        ("cut_off", 7), ("max_tok", 7), ("sec/ans", 7),
    ]
    header = " ".join(f"{name:<{w}}" if i == 0 else f"{name:>{w}}" for i, (name, w) in enumerate(cols))
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(" ".join(f"{s[name]:<{w}}" if name == "model" else f"{s[name]:>{w}}" for name, w in cols))


def review_section(question: dict, per_model: dict[str, tuple[dict, list[str]]], total_flags: int) -> list[str]:
    """The Markdown lines of one question: the reference answer, then the answer of every model."""
    kind = "answerable" if question["gold"] else "unanswerable"
    tag = f" · {total_flags} flags" if total_flags else ""
    lines = [
        f"## {question['id']} · {question['lang']} · {kind} · {question['type']}{tag}\n",
        f"**Q:** {question['question']}\n",
        f"**Gold:** {question['answer']}\n",
    ]
    for model, (row, flags) in per_model.items():
        flag_str = f" `[{', '.join(flags)}]`" if flags else ""
        lines.append(f"**{model}**{flag_str}: {(row.get('answer') or '').strip()}\n")
    return lines


def write_review(path: Path, questions: list[dict], model_answers: dict, counts: dict | None, split: str) -> None:
    """Write a side-by-side Markdown review file, flagged questions first."""
    items = []
    for q in questions:
        per_model = {
            model: (answers[q["id"]], answer_flags(q, answers[q["id"]], (counts or {}).get(q["id"])))
            for model, answers in model_answers.items() if q["id"] in answers
        }
        if per_model:
            items.append((sum(len(flags) for _, flags in per_model.values()), q, per_model))
    items.sort(key=lambda item: (-item[0], item[1]["id"]))
    lines = [f"# Answer review (split: {split})\n", f"Questions: {len(items)} (most flagged first).\n"]
    for total_flags, q, per_model in items:
        lines += review_section(q, per_model, total_flags)
    path.write_text("\n".join(lines), encoding="utf-8")


def check_text_functions() -> None:
    """Refusals, citations and language detection."""
    assert is_refusal("NOT_COVERED: nope.")
    assert is_refusal("**NOT_COVERED** No info.")
    assert not is_refusal("The rule is 5 ECTS. NOT_COVERED: details missing.")
    assert is_partial_not_covered("The rule is 5 ECTS. NOT_COVERED: details missing.")
    assert not is_partial_not_covered("NOT_COVERED: nothing here.")

    assert cited_numbers("Rule [2] and [P4, P5].") == [4, 5]
    assert cited_numbers("Rule [P1, S2; P3, Satz 4] and [P5].") == [1, 3, 5]
    assert is_worded_refusal("Die Passagen enthalten keine Informationen zur Bewerbungsfrist. Sie regeln anderes.")
    assert not is_worded_refusal("Die Frist beträgt vier Wochen [P1]. Ausnahmen gibt es nicht.")
    assert cited_numbers("No citation here.") == []

    assert detect_lang("You need at least 120 ECTS credits for the degree.") == "en"
    assert detect_lang("Du brauchst mindestens 120 ECTS für das Studium.") == "de"
    assert detect_lang("Yes, 5 ECTS.") is None


def self_check() -> None:
    """Small examples for every tag."""
    check_text_functions()
    question = {"lang": "en", "gold": ["doc#§ 1"]}

    def flags(text: str, count: int | None = 5, **changes) -> list[str]:
        return answer_flags({**question, **changes}, {"answer": text, "stopped": "stop"}, count)

    assert "wrong_lang" in flags("Die Regel gilt für alle Studierenden [P1].")
    assert "bad_cite" in flags("It requires five credits for the degree [P9].")
    assert flags("It requires five credits for the degree [P2].") == []
    assert "partial_nc" in flags("It requires five credits [P1]. NOT_COVERED: more.")
    assert flags("It requires five credits for the degree [P9].", count=None) == []
    assert flags("NOT_COVERED: not in the regulations.", gold=[]) == []
    assert "answered_unans" in flags("The fee is 100 euros per semester [P1].", gold=[])
    assert flags("The passages do not contain the fee [P1].", gold=[]) == ["no_marker"]
    assert flags("The passages do not contain the number of credits.") == ["refused_ans", "no_marker"]


def parse_args() -> argparse.Namespace:
    """The command line options."""
    parser = argparse.ArgumentParser(description="Evaluate LLM answers saved by notebooks/compare_llms.ipynb.")
    parser.add_argument("answers_dir", nargs="?", help="Directory containing per-model *.jsonl answer files.")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument("--prompts", default=None, help="Path to the prompts.jsonl used for this run.")
    parser.add_argument("--review", default=str(DEFAULT_REVIEW), help="Output path for Markdown review file.")
    parser.add_argument("--self-check", action="store_true", help="Run built-in checks and exit.")
    args = parser.parse_args()
    if not args.self_check and not args.answers_dir:
        parser.error("answers_dir is required unless --self-check is given")
    return args


def main() -> None:
    """Read the answer files, print the table and write the review file."""
    args = parse_args()
    self_check()
    if args.self_check:
        print("ok")
        return
    answers_dir = Path(args.answers_dir)
    model_answers = {path.stem: load_answers(path) for path in sorted(answers_dir.glob("*.jsonl"))}
    if not model_answers:
        sys.exit(f"no *.jsonl files found in {answers_dir}")
    questions = [q for q in read_jsonl_lenient(QUESTIONS) if args.split in ("all", q.get("split"))]
    counts, note = resolve_passage_counts(answers_dir, args.prompts)
    print(f"Split: {args.split} ({len(questions)} questions) | {note}\n")
    print_table([summarize_model(model, questions, answers, counts) for model, answers in model_answers.items()])

    review_path = Path(args.review)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    write_review(review_path, questions, model_answers, counts, args.split)
    print(f"\nReview written -> {review_path}")


if __name__ == "__main__":
    main()
