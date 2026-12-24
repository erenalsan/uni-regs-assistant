"""Score how well a passage answers a question, with the cross-encoder BAAI/bge-reranker-v2-m3.

An embedding model reads question and passage separately; a cross-encoder reads them together. That is more accurate
but slow (almost a second per pair on the CPU), so it only scores the best candidates of the embedding search.
"""

import functools
import hashlib
import json
import math
from pathlib import Path

MODEL_ID = "BAAI/bge-reranker-v2-m3"
BATCH = 8
MAX_TOKENS = 640  # question, chunk and context fit
CACHE = Path(__file__).resolve().parent.parent / "data" / "processed" / "embeddings" / "rerank.json"

Pair = tuple[str, str]  # (question, passage)


def sigmoid(value: float) -> float:
    """Map the raw model output to 0..1."""
    return 1 / (1 + math.exp(-value))


@functools.cache
def load_model() -> tuple:
    """(tokenizer, model), loaded once, on the GPU if there is one."""
    # imported here because loading torch takes seconds and is not needed when everything is cached
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    return tokenizer, model.to("cuda" if torch.cuda.is_available() else "cpu")


def score_new(pairs: list[Pair]) -> list[float]:
    """Run the model on pairs that are not in the cache yet."""
    import torch

    tokenizer, model = load_model()

    relevance = [0.0] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))  # similar lengths together: less padding
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        questions, passages = zip(*(pairs[i] for i in rows))
        batch = tokenizer(list(questions), list(passages), padding=True, truncation="only_second",
                          max_length=MAX_TOKENS, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            logits = model(**batch).logits[:, 0].tolist()
        for i, logit in zip(rows, logits):
            relevance[i] = sigmoid(logit)
    return relevance


def rerank_scores(pairs: list[Pair]) -> list[float]:
    """Relevance from 0 to 1 of every pair; each pair is scored once and then read from the cache."""
    # shortcut: the keys do not contain MODEL_ID or MAX_TOKENS, delete the cache file when one of them changes
    keys = [hashlib.sha256("\0".join(pair).encode()).hexdigest() for pair in pairs]
    known = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    new = {key: pair for key, pair in zip(keys, pairs) if key not in known}
    if new:
        known |= zip(new, score_new(list(new.values())))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(known))
    return [known[key] for key in keys]
