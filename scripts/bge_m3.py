"""Dense and lexical ("sparse") vectors of BAAI/bge-m3 from one pass, on the CPU.

sentence-transformers only gives the dense vector. The lexical one is a weight per token: a learned BM25 term weight.
"""

import hashlib
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-m3"
BATCH = 8
CACHE = Path(__file__).resolve().parent.parent / "data" / "processed" / "embeddings" / "bge_m3.npz"


def encode_new(texts: list[str]) -> list[tuple[np.ndarray, dict[int, float]]]:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval()
    head = torch.load(hf_hub_download(MODEL_ID, "sparse_linear.pt"), map_location="cpu", weights_only=True)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
    result: list = [None] * len(texts)
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        batch = tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=8192, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            weights = torch.relu(hidden @ head["weight"].float().T + head["bias"].float()).squeeze(-1)
            dense = torch.nn.functional.normalize(hidden[:, 0], dim=-1)
        for i, vector, ids, token_weights in zip(rows, dense, batch["input_ids"], weights):
            lexical: dict[int, float] = {}
            for token, weight in zip(ids.tolist(), token_weights.tolist()):
                if token not in tokenizer.all_special_ids and weight > lexical.get(token, 0):
                    lexical[token] = weight
            result[i] = (vector.numpy(), lexical)
    return result


def load_cache() -> dict[str, tuple[np.ndarray, dict[int, float]]]:
    if not CACHE.exists():
        return {}
    with np.load(CACHE) as stored:
        dense, tokens, weights = stored["dense"], stored["tokens"].tolist(), stored["weights"].tolist()
        ends = np.cumsum(stored["counts"]).tolist()
        return {key: (vector, dict(zip(tokens[a:b], weights[a:b])))
                for key, vector, a, b in zip(stored["keys"].tolist(), dense, [0, *ends], ends)}


def save_cache(known: dict[str, tuple[np.ndarray, dict[int, float]]]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    lexical = [weights for _, weights in known.values()]
    np.savez(CACHE, keys=list(known), dense=np.array([vector for vector, _ in known.values()]),
             counts=[len(w) for w in lexical], tokens=[t for w in lexical for t in w],
             weights=[v for w in lexical for v in w.values()])


def encode(texts: list[str]) -> list[tuple[np.ndarray, dict[int, float]]]:
    """(dense, lexical) per text; every text is encoded once and then read from the cache."""
    keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    known = load_cache()
    new = {k: t for k, t in zip(keys, texts) if k not in known}
    if new:
        print(f"{MODEL_ID}: encoding {len(new)} texts")
        known |= zip(new, encode_new(list(new.values())))
        save_cache(known)
    return [known[k] for k in keys]


def scores(questions: list[str], passages: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(dense, lexical) similarity matrices, questions x passages."""
    encoded = encode(questions + passages)
    q, p = encoded[:len(questions)], encoded[len(questions):]
    dense = np.array([v for v, _ in q]) @ np.array([v for v, _ in p]).T
    lexical = np.array([[sum(w * b.get(t, 0.0) for t, w in a.items()) for _, b in p] for _, a in q])
    return dense, lexical
