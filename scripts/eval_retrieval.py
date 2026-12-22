"""Compare retrievers on the eval questions.

Usage (from the project root, with .venv active):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install sentence-transformers
    python scripts/eval_retrieval.py

Unanswerable questions are left out: they have no chunk to find.
Prints recall@k and MRR@10 per language, once over all chunks and once over only the chunks that apply to the
asker's programme. Writes the rank of every gold chunk to eval/retrieval_ranks.jsonl.
"""

import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
QUESTIONS = ROOT / "eval" / "questions_draft.jsonl"
OUT = ROOT / "eval" / "retrieval_ranks.jsonl"
CACHE = ROOT / "data" / "processed" / "embeddings"  # keyed by model and texts, so changed texts are re-encoded

# name -> (model id, query prefix, passage prefix); e5 was trained with these prefixes
DENSE_MODELS = {
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "bge-m3": ("BAAI/bge-m3", "", ""),
}
K1, B = 1.5, 0.75  # usual BM25 defaults


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25_scores(questions: list[str], passages: list[str]) -> np.ndarray:
    counts = [Counter(tokenize(p)) for p in passages]
    lengths = np.array([sum(c.values()) for c in counts])
    norm = K1 * (1 - B + B * lengths / lengths.mean())
    scores = np.zeros((len(questions), len(passages)))
    for row, question in enumerate(questions):
        for term in tokenize(question):
            tf = np.array([c[term] for c in counts])
            df = np.count_nonzero(tf)
            idf = np.log(1 + (len(passages) - df + 0.5) / (df + 0.5))
            scores[row] += idf * tf * (K1 + 1) / (tf + norm)
    return scores


@lru_cache(maxsize=1)
def load_model(model_id: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, device="cpu")


def encode(model_id: str, texts: list[str]) -> np.ndarray:
    key = hashlib.sha256(json.dumps([model_id, texts]).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.npy"
    if path.exists():
        return np.load(path)
    model = load_model(model_id)
    cut = sum(len(model.tokenizer(t)["input_ids"]) > model.max_seq_length for t in texts)
    print(f"{model_id}: {cut}/{len(texts)} texts longer than {model.max_seq_length} tokens, cut off")
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=8)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def dense_scores(name: str, questions: list[str], passages: list[str]) -> np.ndarray:
    model_id, query_prefix, passage_prefix = DENSE_MODELS[name]
    question_vectors = encode(model_id, [query_prefix + q for q in questions])
    passage_vectors = encode(model_id, [passage_prefix + p for p in passages])
    return question_vectors @ passage_vectors.T


def scope_mask(questions: list[dict], chunks: list[dict]) -> np.ndarray:
    """True where a chunk applies to the question's programme: its own FStuPO plus the general rules of its level."""
    level = {c["programme"]: c["level"] for c in chunks}
    return np.array([[c["programme"] in (q["programme"], f"FIM (all {level[q['programme']]} programmes)")
                      for c in chunks] for q in questions])


def gold_ranks(scores: np.ndarray, question: dict, position: dict[str, int]) -> dict[str, int]:
    """1-based rank of every gold and gold_alt chunk; ties count against the retriever."""
    ids = question["gold"] + question.get("gold_alt", [])
    return {g: int(np.count_nonzero(scores >= scores[position[g]])) for g in ids}


def recall(question: dict, ranks: dict[str, int], k: int) -> float:
    if any(ranks[g] <= k for g in question.get("gold_alt", [])):
        return 1.0
    return float(np.mean([ranks[g] <= k for g in question["gold"]]))


def reciprocal_rank(ranks: dict[str, int]) -> float:
    best = min(ranks.values())
    return 1 / best if best <= 10 else 0.0


def report(name: str, scope: str, questions: list[dict], ranks: list[dict[str, int]]) -> None:
    for lang in ("all", "en", "de"):
        rows = [(q, r) for q, r in zip(questions, ranks) if lang in ("all", q["lang"])]
        recalls = [np.mean([recall(q, r, k) for q, r in rows]) for k in (1, 3, 5, 10)]
        mrr = np.mean([reciprocal_rank(r) for _, r in rows])
        cells = "  ".join(f"{value:.2f}" for value in (*recalls, mrr))
        print(f"{name:8} {scope:10} {lang:4} {len(rows):4}  {cells}")


def self_check() -> None:
    assert bm25_scores(["prag"], ["master in prag", "master in passau"]).argmax() == 0
    both = {"gold": ["a", "b"]}
    assert recall(both, {"a": 1, "b": 9}, 5) == 0.5
    assert recall(both | {"gold_alt": ["c"]}, {"a": 7, "b": 9, "c": 2}, 5) == 1.0
    assert gold_ranks(np.array([0.0, 0.0, 1.0]), {"gold": ["a"]}, {"a": 0}) == {"a": 3}


def main() -> None:
    self_check()
    chunks = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]
    questions = [q for q in map(json.loads, QUESTIONS.read_text(encoding="utf-8").splitlines()) if q["gold"]]
    position = {c["id"]: i for i, c in enumerate(chunks)}
    mask = scope_mask(questions, chunks)
    for row, q in enumerate(questions):
        assert all(mask[row, position[g]] for g in q["gold"] + q.get("gold_alt", [])), f"{q['id']}: gold out of scope"

    texts = [q["question"] for q in questions], [c["text"] for c in chunks]
    all_scores = {"bm25": bm25_scores(*texts)} | {name: dense_scores(name, *texts) for name in DENSE_MODELS}

    print(f"\n{'model':8} {'chunks':10} {'lang':4} {'n':>4}   R@1   R@3   R@5  R@10   MRR")
    with OUT.open("w", encoding="utf-8") as f:
        for name, scores in all_scores.items():
            for scope, scoped in (("all", scores), ("programme", np.where(mask, scores, -np.inf))):
                ranks = [gold_ranks(row, q, position) for row, q in zip(scoped, questions)]
                report(name, scope, questions, ranks)
                for q, r in zip(questions, ranks):
                    f.write(json.dumps({"model": name, "scope": scope, "id": q["id"], "ranks": r}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
