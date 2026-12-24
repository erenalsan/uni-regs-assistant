"""Turn texts into vectors with the embedding model BAAI/bge-m3, on the GPU if there is one.

The model gives two kinds of vectors in one pass:
    dense    1024 numbers for the meaning of the whole text
    lexical  one weight per token, like BM25 but with learned weights ("sparse" in the bge-m3 paper)
sentence-transformers only returns the dense one, so this file runs the model directly.
"""

import functools
import hashlib
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-m3"
BATCH = 8
CACHE = Path(__file__).resolve().parent.parent / "data" / "processed" / "embeddings" / "bge_m3.npz"

Lexical = dict[int, float]  # token id -> weight
Encoded = tuple[np.ndarray, Lexical]  # (dense vector, lexical weights)


def token_weights(token_ids: list[int], weights: list[float], special_ids: set[int]) -> Lexical:
    """Highest weight of every token in a text, without special tokens (padding etc.) and without weight 0."""
    lexical: Lexical = {}
    for token, weight in zip(token_ids, weights):
        if token not in special_ids and weight > lexical.get(token, 0):
            lexical[token] = weight
    return lexical


@functools.cache
def load_model() -> tuple:
    """(tokenizer, model, lexical layer), loaded once."""
    # imported here because loading torch takes seconds and is not needed when everything is cached
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval().to("cuda" if torch.cuda.is_available() else "cpu")
    # the small extra layer that turns the model output into one weight per token
    head = torch.load(hf_hub_download(MODEL_ID, "sparse_linear.pt"), map_location=model.device, weights_only=True)
    return tokenizer, model, head


def encode_new(texts: list[str]) -> list[Encoded]:
    """Run the model on texts that are not in the cache yet."""
    import torch

    tokenizer, model, head = load_model()

    encoded: dict[int, Encoded] = {}  # position in texts -> vectors
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
    for start in range(0, len(order), BATCH):
        rows = order[start:start + BATCH]
        batch = tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=8192,
                          return_tensors="pt").to(model.device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state  # texts x tokens x 1024
            weights = torch.relu(hidden @ head["weight"].float().T + head["bias"].float()).squeeze(-1)
            dense = torch.nn.functional.normalize(hidden[:, 0], dim=-1)  # the first token stands for the whole text
        for i, vector, ids, text_weights in zip(rows, dense, batch["input_ids"], weights):
            lexical = token_weights(ids.tolist(), text_weights.tolist(), set(tokenizer.all_special_ids))
            encoded[i] = vector.cpu().numpy(), lexical
    return [encoded[i] for i in range(len(texts))]


def load_cache() -> dict[str, Encoded]:
    """Text hash -> vectors, as written by save_cache()."""
    if not CACHE.exists():
        return {}
    with np.load(CACHE) as stored:
        tokens, weights = stored["tokens"].tolist(), stored["weights"].tolist()
        ends = np.cumsum(stored["counts"]).tolist()
        starts = [0, *ends]
        return {key: (vector, dict(zip(tokens[start:end], weights[start:end])))
                for key, vector, start, end in zip(stored["keys"].tolist(), stored["dense"], starts, ends)}


def save_cache(known: dict[str, Encoded]) -> None:
    """Store the vectors as plain arrays. The lexical weights of all texts go into one long list; "counts" says how
    many belong to each text. (A pickle would be simpler, but loading one can run code.)"""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    lexical = [weights for _, weights in known.values()]
    np.savez(
        CACHE,
        keys=list(known),
        dense=np.array([vector for vector, _ in known.values()]),
        counts=[len(weights) for weights in lexical],
        tokens=[token for weights in lexical for token in weights],
        weights=[weight for weights in lexical for weight in weights.values()],
    )


def encode(texts: list[str]) -> list[Encoded]:
    """Vectors of every text; each text is encoded once and then read from the cache."""
    keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    known = load_cache()
    new = {key: text for key, text in zip(keys, texts) if key not in known}
    if new:
        print(f"{MODEL_ID}: encoding {len(new)} texts")
        known |= zip(new, encode_new(list(new.values())))
        save_cache(known)
    return [known[key] for key in keys]


def lexical_similarity(question: Lexical, passage: Lexical) -> float:
    """Sum over the shared tokens of weight in the question times weight in the passage."""
    return sum(weight * passage.get(token, 0.0) for token, weight in question.items())


def scores(questions: list[str], passages: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(dense, lexical) similarity matrices with one row per question and one column per passage."""
    encoded = encode(questions + passages)
    question_vectors, passage_vectors = encoded[:len(questions)], encoded[len(questions):]
    # the vectors have length 1, so the dot product is the cosine similarity
    dense = np.array([vector for vector, _ in question_vectors]) @ np.array([vector for vector, _ in passage_vectors]).T
    lexical = np.array([[lexical_similarity(q, p) for _, p in passage_vectors] for _, q in question_vectors])
    return dense, lexical
