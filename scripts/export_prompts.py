"""Write one LLM prompt per eval question: the question plus the passages that the retrieval finds for it.

Usage (from the project root): python scripts/export_prompts.py
Writes eval/prompts.jsonl, the input of notebooks/compare_llms.ipynb. Every model gets exactly the same prompts.
Unanswerable questions are included, to see whether a model admits that the passages do not contain the answer.
"""

import json

import numpy as np

import bge_m3
from eval_retrieval import CHUNKS, QUESTIONS, ROOT, reranked
from programme import in_scope
from translate import is_english

OUT = ROOT / "eval" / "prompts.jsonl"
PASSAGES = 5  # plus the passages they link to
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
    """The best chunks, each followed by the chunks it has to be read with."""
    ids = [i for chunk in best for i in (chunk["id"], *chunk["links"])]
    return [by_id[i] for i in dict.fromkeys(ids)]


def user_message(question: str, passages: list[dict]) -> str:
    language = "English" if is_english(question) else "German"  # small models drift into the language of the passages
    texts = [f"[P{n}] {c['text']}\n{c['context']}".strip() for n, c in enumerate(passages, 1)]
    return "Passages:\n\n" + "\n\n".join(texts) + f"\n\nQuestion: {question}\nAnswer in {language}."


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    by_id = {c["id"]: c for c in chunks}
    texts = [q["question"] for q in questions], [f"{c['text']}\n{c['context']}".strip() for c in chunks]
    allowed = np.array([[in_scope(q, c) for c in chunks] for q in texts[0]])
    scores = reranked(np.where(allowed, bge_m3.scores(*texts)[0], -np.inf), *texts)
    with OUT.open("w", encoding="utf-8") as f:
        for question, row in zip(questions, scores):
            passages = with_links([chunks[i] for i in np.argsort(-row)[:PASSAGES]], by_id)
            f.write(json.dumps({
                "id": question["id"], "lang": question["lang"], "split": question["split"],
                "answerable": bool(question["gold"]), "score": round(float(row.max()) - 1, 4),
                "passages": [c["id"] for c in passages],
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": user_message(question["question"], passages)}],
            }, ensure_ascii=False) + "\n")
    print(f"{len(questions)} prompts -> {OUT.relative_to(ROOT)}, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
