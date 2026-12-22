"""Score question-passage pairs with the cross-encoder BAAI/bge-reranker-v2-m3 (CPU)."""

import hashlib
import json
import math
from pathlib import Path

MODEL_ID = "BAAI/bge-reranker-v2-m3"
BATCH = 8
MAX_TOKENS = 640  # question, chunk and context fit
CACHE = Path(__file__).resolve().parent.parent / "data" / "processed" / "embeddings" / "rerank.json"


def score_new(pairs: list[tuple[str, str]]) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    result = [0.0] * len(pairs)
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        batch = tokenizer([pairs[i][0] for i in rows], [pairs[i][1] for i in rows], padding=True,
                          truncation="only_second", max_length=MAX_TOKENS, return_tensors="pt")
        with torch.inference_mode():
            for i, logit in zip(rows, model(**batch).logits[:, 0].tolist()):
                result[i] = 1 / (1 + math.exp(-logit))
    return result


def rerank_scores(pairs: list[tuple[str, str]]) -> list[float]:
    """Relevance 0..1 per (question, passage); every pair is scored once and then read from the cache."""
    keys = [hashlib.sha256("\0".join(pair).encode()).hexdigest() for pair in pairs]
    known = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    new = {k: pair for k, pair in zip(keys, pairs) if k not in known}
    if new:
        known |= zip(new, score_new(list(new.values())))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(known))
    return [known[k] for k in keys]
