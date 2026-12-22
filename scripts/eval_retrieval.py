"""Compare retrievers on the eval questions.

Usage (from the project root, with .venv active):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install sentence-transformers
    python scripts/eval_retrieval.py

Metrics, over all chunks ("all") and over only the chunks of the asker's programme ("programme", assumes it is known):
    Hit@k   at least one needed passage in the top k
    Rec@k   share of the needed passages in the top k
    All@k   every needed passage in the top k, i.e. the question can be answered completely
    MRR     reciprocal rank of the first needed passage, 0 beyond rank 10
    AUROC   chance that an answerable question has a higher top score than an unanswerable one (0.5 = no signal)
Gold ids name a passage ("<doc>#<§ Abs.>"), not a chunk, so they stay valid when chunking changes. If a passage is
split into several chunks, "evidence" gives the quotes that answer the question; every quote has to be found.
Chunks are delivered together with their "links" (amendments and whom they apply to), so a passage also counts as
found at the rank of a chunk that links to it.
Writes the rank of every gold passage to eval/retrieval_ranks.jsonl.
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
CACHE = ROOT / "data" / "processed" / "embeddings"  # one file per model, keyed by text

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


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def encode(model_id: str, texts: list[str]) -> np.ndarray:
    """Normalized embeddings; every text is encoded once and then read from the cache."""
    path = CACHE / f"{model_id.replace('/', '_')}.npz"
    known = dict(np.load(path)) if path.exists() else {}
    new = [t for t in dict.fromkeys(texts) if text_key(t) not in known]
    if new:
        model = load_model(model_id)
        cut = sum(len(model.tokenizer(t)["input_ids"]) > model.max_seq_length for t in new)
        print(f"{model_id}: encoding {len(new)} texts, {cut} longer than {model.max_seq_length} tokens and cut off")
        known |= zip(map(text_key, new), model.encode(new, normalize_embeddings=True, batch_size=8))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, **known)
    return np.array([known[text_key(t)] for t in texts])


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


def gold_masks(question: dict, chunks: list[dict]) -> dict[str, list[np.ndarray]]:
    """Per gold and gold_alt passage: one mask per quote, True for the chunks of the passage that contain it."""
    masks = {}
    for gold in question["gold"] + question.get("gold_alt", []):
        of_passage = np.array([f"{c['doc']}#{c['ref']}" == gold for c in chunks])
        quotes = question.get("evidence", {}).get(gold)
        if quotes is None and of_passage.sum() != 1:
            raise ValueError(f"{question['id']}: {gold} has {of_passage.sum()} chunks, evidence needed")
        masks[gold] = [of_passage & np.array([quote in c["text"] for c in chunks]) for quote in quotes or [""]]
        if not all(mask.any() for mask in masks[gold]):
            raise ValueError(f"{question['id']}: evidence not found in {gold}")
    return {gold: [with_linking(mask, chunks) for mask in quotes] for gold, quotes in masks.items()}


def with_linking(mask: np.ndarray, chunks: list[dict]) -> np.ndarray:
    """The chunks of the mask and those that link to one of them."""
    wanted = {c["id"] for c, keep in zip(chunks, mask) if keep}
    return mask | np.array([not wanted.isdisjoint(c.get("links", [])) for c in chunks])


def gold_ranks(scores: np.ndarray, masks: dict[str, list[np.ndarray]]) -> dict[str, int]:
    """1-based rank at which all quotes of a passage have been found; ties count against the retriever."""
    return {g: max(int(np.count_nonzero(scores >= scores[mask].max())) for mask in quotes)
            for g, quotes in masks.items()}


def recall(question: dict, ranks: dict[str, int], k: int) -> float:
    if any(ranks[g] <= k for g in question.get("gold_alt", [])):
        return 1.0
    return float(np.mean([ranks[g] <= k for g in question["gold"]]))


def metrics(question: dict, ranks: dict[str, int]) -> list[float]:
    best = min(ranks.values())
    return [best <= 1, best <= 5, recall(question, ranks, 5), recall(question, ranks, 5) == 1,
            recall(question, ranks, 10) == 1, 1 / best if best <= 10 else 0.0]


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    wins = positive[:, None] > negative[None, :]
    ties = positive[:, None] == negative[None, :]
    return float(np.mean(wins + 0.5 * ties))


def report(name: str, scope: str, questions: list[dict], ranks: list[dict], top_scores: np.ndarray) -> None:
    answerable = np.array([bool(q["gold"]) for q in questions])
    slices = {"all": answerable} | {
        f"{field}={value}": answerable & np.array([q[field] == value for q in questions])
        for field, value in (("split", "dev"), ("split", "test"), ("lang", "en"), ("lang", "de"), ("type", "amendment"))
    }
    for label, chosen in slices.items():
        rows = np.mean([metrics(q, r) for q, r, keep in zip(questions, ranks, chosen) if keep], axis=0)
        separation = f"{auroc(top_scores[answerable], top_scores[~answerable]):6.2f}" if label == "all" else ""
        print(f"{name:8} {scope:10} {label:15} {chosen.sum():4} " + " ".join(f"{v:6.2f}" for v in rows) + separation)


def self_check() -> None:
    assert bm25_scores(["prag"], ["master in prag", "master in passau"]).argmax() == 0
    both = {"gold": ["a", "b"]}
    assert recall(both, {"a": 1, "b": 9}, 5) == 0.5
    assert recall(both | {"gold_alt": ["c"]}, {"a": 7, "b": 9, "c": 2}, 5) == 1.0
    chunks = [{"id": ref + text, "doc": "d", "ref": ref, "text": text} for ref, text in (("a", "x"), ("b", "x"), ("a", "y"))]
    masks = gold_masks({"id": "q", "gold": ["d#a"], "evidence": {"d#a": ["x", "y"]}}, chunks)
    assert gold_ranks(np.array([0.1, 0.5, 0.9]), masks) == {"d#a": 3}
    assert metrics(both, {"a": 1, "b": 9}) == [True, True, 0.5, False, True, 1.0]
    assert auroc(np.array([2.0, 1.0]), np.array([1.0])) == 0.75


def main() -> None:
    self_check()
    chunks = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    masks = [gold_masks(q, chunks) for q in questions]
    mask = scope_mask(questions, chunks)
    for row, q in enumerate(questions):
        assert all(mask[row][m].any() for quotes in masks[row].values() for m in quotes), f"{q['id']}: gold out of scope"

    texts = [q["question"] for q in questions], [f"{c['text']}\n{c['context']}".strip() for c in chunks]
    all_scores = {"bm25": bm25_scores(*texts)} | {name: dense_scores(name, *texts) for name in DENSE_MODELS}

    print(f"\n{'model':8} {'chunks':10} {'questions':15} {'n':>4}  Hit@1  Hit@5  Rec@5  All@5 All@10    MRR AUROC")
    with OUT.open("w", encoding="utf-8") as f:
        for name, scores in all_scores.items():
            for scope, scoped in (("all", scores), ("programme", np.where(mask, scores, -np.inf))):
                ranks = [gold_ranks(row, m) for row, m in zip(scoped, masks)]
                report(name, scope, questions, ranks, scoped.max(axis=1))
                for q, r in zip(questions, ranks):
                    f.write(json.dumps({"model": name, "scope": scope, "id": q["id"], "ranks": r}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
