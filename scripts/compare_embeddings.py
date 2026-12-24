"""Compare other embedding models with bge-m3 on the eval questions. Needs a GPU: notebooks/compare_embeddings.ipynb

Usage (from the project root):
    python scripts/compare_embeddings.py encode <name>   score all passages with one model, in its own environment
    python scripts/compare_embeddings.py report          compare the scored models with bge-m3, with the reranker as well
"""

import json
import math
import sys
import time

import numpy as np

import eval_retrieval as ev
from programme import in_scope

SCORES = ev.ROOT / "data" / "processed" / "embeddings"
BATCH = 4

# The revision is fixed because topk runs its own Python code (trust_remote_code); the code of this one was read.
MODELS = {
    "topk-small": {"id": "topk-io/topk-embed-v1-small", "revision": "e54485ebab921f2c18c4d092b3f4c40dcca26781"},
    "nemotron-8b": {"id": "nvidia/Nemotron-3-Embed-8B-BF16", "revision": "70cddd3786bb2d033367b1d67646ea9fdc2aa5b9"},
    "nemotron-1b": {"id": "nvidia/Nemotron-3-Embed-1B-BF16", "revision": "0cdc5d16d358570653f9cbc2cff1f15cdf47cbdb"},
}


def load(name: str):
    """The model with the settings of its model card; both classes have the same methods."""
    import torch
    import sentence_transformers as st

    spec = MODELS[name]
    if name == "topk-small":  # one vector per token instead of one per text
        return st.MultiVectorEncoder(spec["id"], revision=spec["revision"], trust_remote_code=True, device="cuda")
    model = st.SentenceTransformer(spec["id"], revision=spec["revision"], device="cuda",
                                   model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
                                   processor_kwargs={"padding_side": "left"})
    model.max_seq_length = 8192  # longer than every passage, the same limit as for bge-m3
    return model


def encode(name: str) -> None:
    """Save the scores (questions x passages), the time per question and the GPU memory."""
    import torch

    questions = [q["question"] for q in ev.read_jsonl(ev.QUESTIONS)]
    passages = [ev.full_text(c) for c in ev.read_jsonl(ev.CHUNKS)]
    model = load(name)
    model.encode_query(questions[:2])  # the first call is slow and does not count
    documents = model.encode_document(passages, batch_size=BATCH)
    rows, seconds = [], []
    for question in questions:
        start = time.perf_counter()
        row = model.similarity(model.encode_query([question]), documents)
        rows.append(row.float().cpu().numpy()[0])
        seconds.append(time.perf_counter() - start)
    scores = np.array(rows)
    assert scores.shape == (len(questions), len(passages)) and np.isfinite(scores).all()
    SCORES.mkdir(parents=True, exist_ok=True)
    np.save(SCORES / f"scores_{name}.npy", scores)
    cost = {"ms per question": round(1000 * float(np.median(seconds))),
            "GPU GB": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    (SCORES / f"cost_{name}.json").write_text(json.dumps(cost))
    print(name, cost)


def sign_test(better: int, worse: int) -> float:
    """Chance of a difference at least this large if both systems were equally good."""
    n = better + worse
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(max(better, worse), n + 1)) / 2**n)


def complete(questions: list[dict], ranks: list[dict]) -> np.ndarray:
    """All@5 of every question: True if all needed passages are in the top 5."""
    return np.array([bool(r) and ev.recall(q, r, 5) == 1 for q, r in zip(questions, ranks)])


def compare(run: tuple[str, str], baseline: str, questions: list[dict], ranks: dict[tuple, list[dict]]) -> None:
    """Print on how many dev questions a run finds all passages where the baseline does not, and the other way round."""
    dev = np.array([q["split"] == "dev" for q in questions])
    new, old = (complete(questions, ranks[r])[dev] for r in (run, (baseline, run[1])))
    better, worse = int((new & ~old).sum()), int((old & ~new).sum())
    print(f"{run[0]:14} {run[1]:9} against {baseline:9} better {better:3}  worse {worse:3}  "
          f"p = {sign_test(better, worse):.2f}")


def score_runs(questions: list[dict], chunks: list[dict]) -> dict[tuple[str, str], np.ndarray]:
    """(system, chunks searched) -> scores; "+r" is the reranker on the ten best, as in the assistant."""
    texts = [q["question"] for q in questions], [ev.full_text(c) for c in chunks]
    systems = {"bge-m3": ev.bge_m3.scores(*texts)[0]}
    systems |= {name: np.load(path) for name in MODELS if (path := SCORES / f"scores_{name}.npy").exists()}
    guessed = np.array([[in_scope(q["question"], c) for c in chunks] for q in questions])
    runs = {}
    for name, scores in systems.items():
        assert scores.shape == guessed.shape, f"{name} was scored with other passages, encode it again"
        runs[name, "all"] = scores
        runs[name, "guessed"] = np.where(guessed, scores, -np.inf)
        runs[f"{name}+r", "guessed"] = ev.reranked(runs[name, "guessed"], *texts)
    return runs


def report() -> None:
    """The table of eval_retrieval.py for every model, then the comparison with bge-m3."""
    ev.self_check()
    assert sign_test(3, 0) == 0.25 and sign_test(2, 2) == 1.0
    questions, chunks = ev.read_jsonl(ev.QUESTIONS), ev.read_jsonl(ev.CHUNKS)
    masks = [ev.gold_masks(q, chunks) for q in questions]
    runs = score_runs(questions, chunks)
    ranks = {run: [ev.gold_ranks(row, mask) for row, mask in zip(scores, masks)] for run, scores in runs.items()}
    print(f"\n{'system':14} {'chunks':10} {'questions':15} {'n':>4}  Hit@1  Hit@5  Rec@5  All@5 All@10    MRR AUROC")
    for (name, scope), scores in runs.items():
        ev.report(f"{name:14}", scope, questions, ranks[name, scope], scores.max(axis=1))
    print("\nAll@5 on the dev questions")
    for name, scope in runs:
        if name.startswith("bge-m3"):
            continue
        if not name.endswith("+r"):
            compare((name, scope), "bge-m3", questions, ranks)
        if scope == "guessed":  # the assistant uses bge-m3 with the reranker
            compare((name, scope), "bge-m3+r", questions, ranks)
    for name in MODELS:
        if (path := SCORES / f"cost_{name}.json").exists():
            print(name, path.read_text())


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    elif len(sys.argv) == 3 and sys.argv[1] == "encode" and sys.argv[2] in MODELS:
        encode(sys.argv[2])
    else:
        sys.exit(f"{__doc__}\nnames: {', '.join(MODELS)}")
