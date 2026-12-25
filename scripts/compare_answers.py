"""Answer the dev questions in four ways, to see what helps the assistant; see notebooks/compare_answers.ipynb.

    today      the programme is guessed from the question, the model answers at once
    programme  the student has chosen the programme on the page
    thorough   programme, and the model thinks before it answers
    checked    programme, and the model checks its answer against the passages in a second step
    notes      today, and the model picks sentences of the regulations that the answer should have mentioned

Usage (from the project root):
    python scripts/compare_answers.py search   find the passages; before the language model needs the GPU
    python scripts/compare_answers.py ask      answer; finished answers are kept, so it can be started again
With "test" at the end, both use the test questions and only the ways that were kept: today and programme.
"ask notes" adds only the notes to the saved answers of today; it needs no search.
Writes prompts_options.jsonl and answers_options.jsonl (or prompts_test.jsonl and answers_test.jsonl) to eval/variants/.
The answers are graded afterwards.
"""

import json
import re
import sys
import time

from eval_answers import REFUSAL_RE
from eval_retrieval import QUESTIONS, ROOT, read_jsonl
from export_prompts import SYSTEM, prompt_texts, user_message

sys.path.insert(0, str(ROOT / "src"))
import assistant  # noqa: E402  the code of the page is what gets measured

RUN = sys.argv[2] if len(sys.argv) > 2 else "dev"
SPLIT = "test" if RUN == "test" else "dev"
NAME = "test" if SPLIT == "test" else "options"
PROMPTS = ROOT / "eval" / "variants" / f"prompts_{NAME}.jsonl"
ANSWERS = ROOT / "eval" / "variants" / f"answers_{NAME}.jsonl"
WAYS = {"dev": ["today", "programme", "thorough", "checked", "notes"], "notes": ["notes"],
        "test": ["today", "programme"]}
DRAFTS = {"checked": "programme", "notes": "today"}  # these ways continue the answer of another way
CHECK = """That was a draft. Check it against the passages, one statement after the other:
- Correct or delete what the passages do not say, and conditions that are applied to the wrong students.
- Add a condition, deadline or exception only if the question asks for it or the student would act wrongly without it.
- If the draft says NOT_COVERED although the passages answer the question, answer it.
Write only the final answer, by the same rules, in the same language and with citations. Do not mention the draft or \
the check. If the draft is right, repeat it unchanged."""
NOTES = """These are the sentences of the passages, with new numbers:
{sentences}

Which of them should the student read in addition to your answer? Choose a sentence only if all of this is true:
- It contains a condition, deadline, exception or consequence that belongs to exactly this question.
- It applies to this student.
- Your answer does not mention it, and the student could act wrongly without it.
Choose at most {most}, the most important one first. Often there is none: then write only NONE.
Write one line per sentence and nothing else: {line}"""
MOST_NOTES = 3
MAX_SENTENCE = 700  # characters; longer ones are whole lists or tables, too long to read as a note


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


def sentences(prompt: str) -> list[tuple[str, str]]:
    """(passage number, sentence) for the sentences of all passages, without tables and shortened quotes."""
    found = {}
    for passage in re.split(r"\n\n(?=\[P\d+\] )", prompt[:prompt.rindex("\n\nQuestion: ")])[1:]:
        number = re.match(r"\[P(\d+)\]", passage)[1]
        for line in passage.split("\n")[1:]:  # the first line is the heading
            for sentence in re.split(r"(?=\[\d+\] )", line):
                sentence = re.sub(r"^\[\d+\] ", "", sentence).strip()
                if 25 < len(sentence) <= MAX_SENTENCE and "|" not in sentence and not sentence.endswith("…"):
                    found.setdefault(sentence, number)
    return [(number, sentence) for sentence, number in found.items()]


def chosen_notes(reply: str, choices: list[tuple[str, str]], is_english: bool) -> list[str]:
    """The chosen sentences as the regulations have them; the model only gives the number and the translation."""
    form = r"\W*(\d+)\W*?\|(.+)" if is_english else r"\W*(\d+)\W*()"  # strict: a translation can contain numbers too
    notes = {}
    for line in reply.splitlines():
        match = re.fullmatch(form, line)
        if match and 1 <= int(match[1]) <= len(choices):
            passage, sentence = choices[int(match[1]) - 1]
            translation = f"\n  ({match[2].strip()})" if is_english else ""
            notes.setdefault(match[1], f"- \"{sentence}\" [P{passage}]{translation}")
    return list(notes.values())[:MOST_NOTES]


def with_notes(messages: list[dict], draft: str) -> tuple[str, str]:
    """(draft plus the sentences to read as well, raw reply of the model). A refusal stays as it is."""
    if REFUSAL_RE.match(draft):
        return draft, ""
    prompt = messages[-1]["content"]
    is_english = prompt.endswith("Answer in English.")
    choices = sentences(prompt)
    listed = "\n".join(f"{number}. {sentence}" for number, (_, sentence) in enumerate(choices, 1))
    line = "number | its English translation" if is_english else "only its number"
    request = NOTES.format(sentences=listed, most=MOST_NOTES, line=line)
    reply = assistant.ask_model([*messages, {"role": "assistant", "content": draft},
                                 {"role": "user", "content": request}])
    notes = chosen_notes(reply, choices, is_english)
    title = "Also check:" if is_english else "Auch beachten:"
    return "\n".join([f"{draft}\n\n{title}", *notes]) if notes else draft, reply


def reply_to(way: str, messages: list[dict], draft: dict | None) -> dict:
    """Answer and seconds; a way with a draft continues its conversation and includes its time."""
    if way == "checked":
        messages = [*messages, {"role": "assistant", "content": draft["answer"]}, {"role": "user", "content": CHECK}]
    start = time.perf_counter()
    more = {}
    if way == "notes":
        answer, more["reply"] = with_notes(messages, draft["answer"])
    else:
        answer = assistant.ask_model(messages, think=way == "thorough")
    seconds = time.perf_counter() - start + (draft["seconds"] if draft else 0)
    return {"answer": answer, "seconds": round(seconds, 2), **more}


def ask() -> None:
    """Answer every question in every way. One line per answer, written at once so that nothing gets lost."""
    prompts = {(row["scope"], row["id"]): row["messages"] for row in read_jsonl(PROMPTS)}
    done = {(row["way"], row["id"]): row for row in read_jsonl(ANSWERS)} if ANSWERS.exists() else {}
    ids = list(dict.fromkeys(question_id for _, question_id in prompts))
    for way in WAYS[RUN]:
        start, failed = time.time(), []
        for question_id in ids:
            draft = done.get((DRAFTS.get(way), question_id))
            if (way, question_id) in done or (way in DRAFTS and not draft):
                continue
            messages = prompts["today" if way in ("today", "notes") else "programme", question_id]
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
    if sys.argv[1:2] not in (["search"], ["ask"]) or sys.argv[2:] not in ([], ["test"], ["notes"]):
        sys.exit(__doc__)
    search() if sys.argv[1] == "search" else ask()
