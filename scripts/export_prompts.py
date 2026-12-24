"""Write one LLM prompt per eval question: the question plus the passages that the retrieval finds for it.

Usage (from the project root): python scripts/export_prompts.py
Writes eval/prompts.jsonl, the input of notebooks/compare_llms.ipynb. Every model gets exactly the same prompts.
Unanswerable questions are included, to see whether a model admits that the passages do not contain the answer.
"""

import json
import re
import sys

import numpy as np

import bge_m3
from eval_retrieval import CHUNKS, QUESTIONS, ROOT, full_text, read_jsonl, reranked
from programme import in_scope
from translate import is_english

OUT = ROOT / "eval" / "prompts.jsonl"
PASSAGES = 5  # plus the passages they link to
MAX_PASSAGES = 6  # with the linked ones; more only makes the prompt slower to read (eval/results.md, step 10)
# The passages contain sentence numbers such as "[2]", so passages are called [P2] to keep the two apart.
# The sentence numbers stay in the text because rules refer to them ("Satz 2").
SYSTEM = """You answer questions of students about the study and examination regulations of the Faculty of Computer \
Science and Mathematics (FIM), University of Passau.
Rules:
- Use only the passages below. Do not add anything from your own knowledge.
- Answer in at most five sentences, in the language named after the question.
- After every statement cite its passage, for example [P2]. Plain numbers such as [2] inside a passage only count its \
sentences; never cite them.
- If the rule differs between programmes, or between students who started at different times, say which rule applies to whom.
- If the passages do not answer the question, begin the answer with NOT_COVERED and say in one sentence that the \
regulations you have do not answer it."""


def with_links(best: list[dict], by_id: dict[str, dict]) -> list[dict]:
    """The best chunks, each followed by the chunks it has to be read with, at most MAX_PASSAGES in all."""
    ids = [chunk_id for chunk in best for chunk_id in (chunk["id"], *chunk["links"])]
    unique = list(dict.fromkeys(ids))  # dict.fromkeys drops repeated ids, keeps the order
    return [by_id[chunk_id] for chunk_id in unique[:MAX_PASSAGES]]


def plain(text: str) -> str:
    """The text on one line and without sentence numbers, the way references.quote() writes quotes."""
    return re.sub(r"\s+", " ", re.sub(r"\[\d+\] ", "", text))


def is_repeated(line: str, present: str) -> bool:
    """Whether a context line quotes the beginning of a whole passage that is in the prompt anyway.
    A quoted sentence ("Abs. 1 Satz 2: ...") stays, because it points to the exact place."""
    label, _, quoted = line.partition(": ")
    return bool(re.fullmatch(r"(§ \S+ ?)?((Abs|Nr)\. \S+)?", label)) and quoted.endswith(" …") \
        and plain(quoted).removesuffix(" …") in present


def prompt_texts(passages: list[dict]) -> list[str]:
    """Text and quotes of every passage, without the quotes that repeat a passage of the same document and prompt."""
    texts = []
    for chunk in passages:
        present = "\n".join(plain(other["text"]) for other in passages if other["doc"] == chunk["doc"])
        quotes = [line for line in chunk["context"].splitlines() if not is_repeated(line, present)]
        texts.append("\n".join([chunk["text"], *quotes]).strip())
    return texts


def user_message(question: str, passages: list[str]) -> str:
    """The numbered passages, the question, and the language of the answer."""
    # named explicitly because small models drift into the language of the passages
    language = "English" if is_english(question) else "German"
    numbered = "\n\n".join(f"[P{number}] {text}" for number, text in enumerate(passages, 1))
    return f"Passages:\n\n{numbered}\n\nQuestion: {question}\nAnswer in {language}."


def prompt_record(question: dict, passages: list[dict], top_score: float) -> dict:
    """One line of the output: the chat messages, plus what is needed to judge the answers later."""
    return {
        "id": question["id"],
        "lang": question["lang"],
        "split": question["split"],
        "answerable": bool(question["gold"]),
        "score": round(top_score - 1, 4),  # reranked() adds 1 to the reranker score
        "passages": [chunk["id"] for chunk in passages],
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(question["question"], prompt_texts(passages))},
        ],
    }


def self_check() -> None:
    """A quote goes only when its passage is in the prompt."""
    rule = {"doc": "d", "text": "Header\n(3) [1] Eins gilt.\n[2] Zwei gilt.", "context": ""}
    citing = {"doc": "d", "text": "Header\n(1) Siehe Abs. 3.",
              "context": "Abs. 3: Eins gilt. Zwei …\nAbs. 3 Satz 2: Zwei gilt."}
    assert prompt_texts([citing, rule])[0] == "Header\n(1) Siehe Abs. 3.\nAbs. 3 Satz 2: Zwei gilt."
    assert prompt_texts([citing])[0].count("\n") == 3


def main() -> None:
    """Search passages for every question the way the assistant will, and write the prompts."""
    self_check()
    chunks, questions = read_jsonl(CHUNKS), read_jsonl(QUESTIONS)
    if "--dev-only" in sys.argv:
        questions = [q for q in questions if q["split"] == "dev"]
    by_id = {chunk["id"]: chunk for chunk in chunks}
    question_texts = [q["question"] for q in questions]
    passage_texts = [full_text(chunk) for chunk in chunks]

    dense, _ = bge_m3.scores(question_texts, passage_texts)
    allowed = np.array([[in_scope(q, chunk) for chunk in chunks] for q in question_texts])
    scores = reranked(np.where(allowed, dense, -np.inf), question_texts, passage_texts)

    with OUT.open("w", encoding="utf-8") as f:
        for question, row in zip(questions, scores):
            best = [chunks[i] for i in np.argsort(-row)[:PASSAGES]]
            record = prompt_record(question, with_links(best, by_id), float(row.max()))
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(questions)} prompts -> {OUT.relative_to(ROOT)}, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
