"""Answer the dev questions in four ways, to see what helps the assistant; see notebooks/compare_answers.ipynb.

    today      the programme is guessed from the question, the model answers at once
    programme  the student has chosen the programme on the page
    thorough   programme, and the model thinks before it answers
    checked    programme, and the model checks its answer against the passages in a second step

Usage (from the project root):
    python scripts/compare_answers.py search   find the passages; before the language model needs the GPU
    python scripts/compare_answers.py ask      answer; finished answers are kept, so it can be started again
With "test" at the end, both use the test questions and only the ways that were kept: today and programme.
Writes prompts_options.jsonl and answers_options.jsonl (or prompts_test.jsonl and answers_test.jsonl) to eval/variants/.
The answers are graded afterwards.
"""

import json
import sys
import time

from eval_retrieval import QUESTIONS, ROOT, read_jsonl
from export_prompts import SYSTEM, prompt_texts, user_message

sys.path.insert(0, str(ROOT / "src"))
import assistant  # noqa: E402  the code of the page is what gets measured

SPLIT = "test" if sys.argv[2:] == ["test"] else "dev"
NAME = "test" if SPLIT == "test" else "options"
PROMPTS = ROOT / "eval" / "variants" / f"prompts_{NAME}.jsonl"
ANSWERS = ROOT / "eval" / "variants" / f"answers_{NAME}.jsonl"
WAYS = ["today", "programme"] + (["thorough", "checked"] if SPLIT == "dev" else [])  # "checked" needs "programme"
CHECK = """That was a draft. Check it against the passages, one statement after the other:
- Correct or delete what the passages do not say, and conditions that are applied to the wrong students.
- Add a condition, deadline or exception only if the question asks for it or the student would act wrongly without it.
- If the draft says NOT_COVERED although the passages answer the question, answer it.
Write only the final answer, by the same rules, in the same language and with citations. Do not mention the draft or \
the check. If the draft is right, repeat it unchanged."""


def search() -> None:
    """Write two prompts per question: with the guessed and with the chosen programme."""
    rows = []
    for question in read_jsonl(QUESTIONS):
        if question["split"] != SPLIT:
            continue
        for scope, programme in (("today", None), ("programme", question["programme"])):
            passages = assistant.find_passages(question["question"], programme)
            message = user_message(question["question"], prompt_texts(passages))
            rows.append({"id": question["id"], "scope": scope, "passages": [chunk["id"] for chunk in passages],
                         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}]})
    PROMPTS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(len(rows), "prompts ->", PROMPTS.relative_to(ROOT))


def reply_to(way: str, messages: list[dict], draft: dict | None) -> dict:
    """Answer and seconds; "checked" continues the conversation of the draft and includes its time."""
    if way == "checked":
        messages = [*messages, {"role": "assistant", "content": draft["answer"]}, {"role": "user", "content": CHECK}]
    start = time.perf_counter()
    answer = assistant.ask_model(messages, think=way == "thorough")
    seconds = time.perf_counter() - start + (draft["seconds"] if way == "checked" else 0)
    return {"answer": answer, "seconds": round(seconds, 2)}


def ask() -> None:
    """Answer every question in every way. One line per answer, written at once so that nothing gets lost."""
    prompts = {(row["scope"], row["id"]): row["messages"] for row in read_jsonl(PROMPTS)}
    done = {(row["way"], row["id"]): row for row in read_jsonl(ANSWERS)} if ANSWERS.exists() else {}
    ids = list(dict.fromkeys(question_id for _, question_id in prompts))
    for way in WAYS:
        start, failed = time.time(), []
        for question_id in ids:
            draft = done.get(("programme", question_id))
            if (way, question_id) in done or (way == "checked" and not draft):
                continue
            messages = prompts["today" if way == "today" else "programme", question_id]
            try:
                row = {"id": question_id, "way": way, **reply_to(way, messages, draft)}
            except assistant.ModelError as error:  # for example all tokens used for thinking
                failed.append(f"{question_id}: {error}")
                continue
            done[way, question_id] = row
            with ANSWERS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        seconds = sorted(row["seconds"] for (w, _), row in done.items() if w == way)
        median = seconds[len(seconds) // 2] if seconds else 0
        print(f"{way}: {len(seconds)} of {len(ids)} answers, median {median} s, longest {max(seconds, default=0)} s, "
              f"{(time.time() - start) / 60:.0f} min, failed: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] not in (["search"], ["ask"]) or sys.argv[2:] not in ([], ["test"]):
        sys.exit(__doc__)
    search() if sys.argv[1] == "search" else ask()
