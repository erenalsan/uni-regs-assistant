"""Find the passages for a question: bge-m3 compares meanings, a reranker sorts the ten best passages again.

The assistant, the evaluation and the prompts all use this file, so what is measured is what runs.
"""

import numpy as np

import bge_m3
from programme import in_scope
from rerank import rerank_scores

RERANKED = 10  # candidates per question; 20 is not better on dev and takes twice as long
PASSAGES = 5  # plus the passages they link to
MAX_PASSAGES = 6  # with the linked ones; more only makes the prompt slower to read (eval/results.md, step 10)


def full_text(chunk: dict) -> str:
    """What is searched of a chunk: its text and the passages it quotes."""
    return f"{chunk['text']}\n{chunk['context']}".strip()


def scope_mask(questions: list[str], chunks: list[dict], programme: str | None = None) -> np.ndarray:
    """True where a chunk can apply to the chosen programme, or else to the one the question names."""
    return np.array([[in_scope(question, chunk, programme) for chunk in chunks] for question in questions])


def reranked(scores: np.ndarray, questions: list[str], passages: list[str]) -> np.ndarray:
    """The best candidates of every question get 1 + their reranker score, so that they stay ahead of the others."""
    result = scores - scores[np.isfinite(scores)].max()  # at most 0, so below every reranked passage
    # (row, column) of the candidates: every question number RERANKED times, next to the numbers of its best passages
    rows = np.repeat(np.arange(len(questions)), RERANKED)
    columns = np.argsort(-scores, axis=1)[:, :RERANKED].ravel()
    pairs = [(questions[row], passages[column]) for row, column in zip(rows, columns)]
    result[rows, columns] = 1 + np.array(rerank_scores(pairs))
    return result


def search(questions: list[str], chunks: list[dict], programme: str | None = None) -> np.ndarray:
    """One score per question (row) and chunk (column). Without a programme, the question decides what is searched."""
    texts = [full_text(chunk) for chunk in chunks]
    dense, _ = bge_m3.scores(questions, texts)
    allowed = scope_mask(questions, chunks, programme)
    return reranked(np.where(allowed, dense, -np.inf), questions, texts)


def best_passages(scores: np.ndarray, chunks: list[dict]) -> list[dict]:
    """The best chunks of one question, each followed by the chunks it has to be read with, at most MAX_PASSAGES."""
    by_id = {chunk["id"]: chunk for chunk in chunks}
    best = [chunks[i] for i in np.argsort(-scores)[:PASSAGES]]
    ids = [chunk_id for chunk in best for chunk_id in (chunk["id"], *chunk["links"])]
    unique = list(dict.fromkeys(ids))  # dict.fromkeys drops repeated ids, keeps the order
    return [by_id[chunk_id] for chunk_id in unique[:MAX_PASSAGES]]
