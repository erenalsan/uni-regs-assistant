"""Write one LLM prompt per eval question: the question plus the passages that the search finds for it.

Usage (from the project root): python scripts/export_prompts.py [--dev-only]
Writes eval/prompts.jsonl, the input of notebooks/compare_llms.ipynb. Every model gets exactly the same prompts.
Unanswerable questions are included, to see whether a model admits that the passages do not contain the answer.
"""

import sys

from common import CHUNKS, PROMPTS, QUESTIONS, ROOT, read_jsonl, write_jsonl
from prompt import prompt_messages, prompt_texts
from search import best_passages, search


def prompt_record(question: dict, passages: list[dict], top_score: float) -> dict:
    """One line of the output: the chat messages, plus what is needed to judge the answers later."""
    return {
        "id": question["id"],
        "lang": question["lang"],
        "split": question["split"],
        "answerable": bool(question["gold"]),
        "score": round(top_score - 1, 4),  # reranked() adds 1 to the reranker score
        "passages": [chunk["id"] for chunk in passages],
        "messages": prompt_messages(question["question"], prompt_texts(passages)),
    }


def main() -> None:
    """Search passages for every question the way the assistant does, and write the prompts."""
    chunks, questions = read_jsonl(CHUNKS), read_jsonl(QUESTIONS)
    if "--dev-only" in sys.argv:
        questions = [q for q in questions if q["split"] == "dev"]
    scores = search([q["question"] for q in questions], chunks)
    write_jsonl(PROMPTS, (prompt_record(question, best_passages(row, chunks), float(row.max()))
                          for question, row in zip(questions, scores)))
    print(f"{len(questions)} prompts -> {PROMPTS.relative_to(ROOT)}, {PROMPTS.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
