"""Compare retrievers on the eval questions.

Usage (from the project root, with .venv active):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers sentencepiece sacremoses
    python scripts/eval_retrieval.py            # about a minute
    python scripts/eval_retrieval.py --rerank   # plus the reranker, about 8 s per question that is not cached yet

Chunks searched: "all"; "guessed" = those of the programme or level that the question names (programme.py), all if it
names none; "programme" = those of the asker's programme, which a real assistant only knows if it asks.

Metrics:
    Hit@k   at least one needed passage in the top k
    Rec@k   share of the needed passages in the top k
    All@k   every needed passage in the top k, i.e. the question can be answered completely
    MRR     reciprocal rank of the first needed passage, 0 beyond rank 10
    AUROC   chance that an answerable question has a higher top score than an unanswerable one (0.5 = no signal)
Gold ids name a passage ("<doc>#<§ Abs.>"), not a chunk, so they stay valid when chunking changes. If a passage is
split into several chunks, "evidence" gives the quotes that answer the question; every quote has to be found.
Chunks are delivered together with their "links" (amendments and whom they apply to), so a passage also counts as
found at the rank of a chunk that links to it.
Refusal: the assistant answers if the top score reaches a threshold chosen on the dev questions.
    needless    answerable questions that are refused
    wrong       unanswerable questions that are answered
    incomplete  answerable questions that are answered although a needed passage is missing in the top 5
Writes the rank of every gold passage to eval/retrieval_ranks.jsonl.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import bge_m3
from programme import in_scope
from rerank import rerank_scores
from translate import to_german

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
QUESTIONS = ROOT / "eval" / "questions_draft.jsonl"
OUT = ROOT / "eval" / "retrieval_ranks.jsonl"
LEXICAL_WEIGHT = 0.2  # chosen on dev from 0.1, 0.2, 0.3, 0.5 and 1
RERANKED = 10  # candidates per question; 20 is not better on dev and takes twice as long
MAX_NEEDLESS = 0.05  # share of answerable dev questions the strict threshold may refuse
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


def reranked(scores: np.ndarray, questions: list[str], passages: list[str]) -> np.ndarray:
    """The best candidates of every question get 1 + their reranker score, so that they stay ahead of the others."""
    result = scores - scores[np.isfinite(scores)].max()  # at most 0
    rows = np.repeat(np.arange(len(questions)), RERANKED)
    columns = np.argsort(-scores, axis=1)[:, :RERANKED].ravel()
    result[rows, columns] = 1 + np.array(rerank_scores([(questions[r], passages[c]) for r, c in zip(rows, columns)]))
    return result


def system_scores(questions: list[str], passages: list[str]) -> dict[str, np.ndarray]:
    """One matrix (questions x passages) per system; every system after bge-m3 adds one part to it."""
    german = to_german(questions)
    dense, lexical = bge_m3.scores(questions, passages)
    german_dense, _ = bge_m3.scores(german, passages)
    return {
        "bm25": bm25_scores(questions, passages),
        "bge-m3": dense,
        "+lexical": dense + LEXICAL_WEIGHT * lexical,
        "+german": (dense + german_dense) / 2,
    }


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


def refusal_rates(top: np.ndarray, complete: np.ndarray, answerable: np.ndarray, threshold: float) -> list[float]:
    """[needless, wrong, incomplete], see above."""
    answered = top >= threshold
    return [float(np.mean(~answered[answerable])), float(np.mean(answered[~answerable])),
            float(np.mean((answered & ~complete)[answerable]))]


def thresholds(top: np.ndarray, answerable: np.ndarray) -> dict[str, float]:
    """balanced: fewest needless plus wrong answers; lenient: at most MAX_NEEDLESS refusals."""
    none_missing = np.ones_like(answerable)
    rates = {t: refusal_rates(top, none_missing, answerable, t)[:2] for t in np.unique(top)}
    return {"balanced": min(rates, key=lambda t: sum(rates[t])),
            "lenient": max(t for t, (needless, _) in rates.items() if needless <= MAX_NEEDLESS)}


def report_refusal(name: str, scope: str, questions: list[dict], ranks: list[dict], top: np.ndarray) -> None:
    answerable = np.array([bool(q["gold"]) for q in questions])
    complete = np.array([bool(r) and recall(q, r, 5) == 1 for q, r in zip(questions, ranks)])
    split = {value: np.array([q["split"] == value for q in questions]) for value in ("dev", "test")}
    for label, threshold in thresholds(top[split["dev"]], answerable[split["dev"]]).items():
        rates = [refusal_rates(top[m], complete[m], answerable[m], threshold) for m in split.values()]
        cells = "   ".join(" ".join(f"{v:9.2f}" for v in row) for row in rates)
        print(f"{name:8} {scope:10} {label:9} {threshold:9.3f}   {cells}")


def self_check() -> None:
    assert bm25_scores(["prag"], ["master in prag", "master in passau"]).argmax() == 0
    both = {"gold": ["a", "b"]}
    assert recall(both, {"a": 1, "b": 9}, 5) == 0.5
    assert recall(both | {"gold_alt": ["c"]}, {"a": 7, "b": 9, "c": 2}, 5) == 1.0
    chunks = [{"id": ref + text, "doc": "d", "ref": ref, "text": text} for ref, text in (("a", "x"), ("b", "x"), ("a", "y"))]
    masks = gold_masks({"id": "q", "gold": ["d#a"], "evidence": {"d#a": ["x", "y"]}}, chunks)
    assert gold_ranks(np.array([0.1, 0.5, 0.9]), masks) == {"d#a": 3}
    assert metrics(both, {"a": 1, "b": 9}) == [True, True, 0.5, False, True, 1.0]
    top, answerable = np.array([0.9, 0.8, 0.7, 0.2]), np.array([True, True, False, False])
    assert thresholds(top, answerable) == {"balanced": 0.8, "lenient": 0.8}
    assert refusal_rates(top, np.array([True, False, False, False]), answerable, 0.6) == [0.0, 0.5, 0.5]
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
    scopes = {"all": np.ones_like(mask), "guessed": np.array([[in_scope(q, c) for c in chunks] for q in texts[0]]),
              "programme": mask}
    runs = {(name, scope): np.where(allowed, scores, -np.inf)
            for name, scores in system_scores(*texts).items() for scope, allowed in scopes.items()}
    if "--rerank" in sys.argv:
        runs["+rerank", "guessed"] = reranked(runs["bge-m3", "guessed"], *texts)

    ranks = {run: [gold_ranks(row, m) for row, m in zip(scores, masks)] for run, scores in runs.items()}
    print(f"\n{'system':8} {'chunks':10} {'questions':15} {'n':>4}  Hit@1  Hit@5  Rec@5  All@5 All@10    MRR AUROC")
    for run, scores in runs.items():
        report(*run, questions, ranks[run], scores.max(axis=1))
    print(f"\n{'':41}{'dev':>9} {'':22}{'test':>9}\n{'system':8} {'chunks':10} {'threshold':20}"
          + "  ".join([" needless     wrong incomplete"] * 2))
    for run, scores in runs.items():
        report_refusal(*run, questions, ranks[run], scores.max(axis=1))
    OUT.write_text("".join(
        json.dumps({"model": name, "scope": scope, "id": q["id"], "ranks": r}, ensure_ascii=False) + "\n"
        for (name, scope), rows in ranks.items() for q, r in zip(questions, rows)), encoding="utf-8")


if __name__ == "__main__":
    main()
