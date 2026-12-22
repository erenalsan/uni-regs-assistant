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
MAX_NEEDLESS = 0.05  # share of answerable dev questions that the lenient threshold may refuse
K1, B = 1.5, 0.75  # usual BM25 defaults


def read_jsonl(path: Path) -> list[dict]:
    """One dict per line of the file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def full_text(chunk: dict) -> str:
    """What is searched and shown of a chunk: its text and the passages it quotes."""
    return f"{chunk['text']}\n{chunk['context']}".strip()


def tokenize(text: str) -> list[str]:
    """Lower-case words."""
    return re.findall(r"\w+", text.lower())


def bm25_scores(questions: list[str], passages: list[str]) -> np.ndarray:
    """Classic keyword search as the baseline: rare words count more, long passages count less."""
    counts = [Counter(tokenize(p)) for p in passages]
    lengths = np.array([sum(c.values()) for c in counts])
    norm = K1 * (1 - B + B * lengths / lengths.mean())
    scores = np.zeros((len(questions), len(passages)))
    for row, question in enumerate(questions):
        for term in tokenize(question):
            tf = np.array([c[term] for c in counts])  # how often the term is in each passage
            df = np.count_nonzero(tf)  # how many passages have it
            idf = np.log(1 + (len(passages) - df + 0.5) / (df + 0.5))
            scores[row] += idf * tf * (K1 + 1) / (tf + norm)
    return scores


def reranked(scores: np.ndarray, questions: list[str], passages: list[str]) -> np.ndarray:
    """The best candidates of every question get 1 + their reranker score, so that they stay ahead of the others."""
    result = scores - scores[np.isfinite(scores)].max()  # at most 0, so below every reranked passage
    # (row, column) of the candidates: every question number RERANKED times, next to the numbers of its best passages
    rows = np.repeat(np.arange(len(questions)), RERANKED)
    columns = np.argsort(-scores, axis=1)[:, :RERANKED].ravel()
    pairs = [(questions[row], passages[column]) for row, column in zip(rows, columns)]
    result[rows, columns] = 1 + np.array(rerank_scores(pairs))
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
    evidence = question.get("evidence", {})
    for gold in question["gold"] + question.get("gold_alt", []):
        of_passage = np.array([f"{c['doc']}#{c['ref']}" == gold for c in chunks])
        quotes = evidence.get(gold)
        if quotes is None and of_passage.sum() != 1:
            raise ValueError(f"{question['id']}: {gold} has {of_passage.sum()} chunks, evidence needed")
        # without quotes the passage is a single chunk; the empty quote "" is in every text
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
    def rank(mask: np.ndarray) -> int:
        """Rank of the first chunk with the quote."""
        best = scores[mask].max()
        return int(np.count_nonzero(scores >= best))

    return {gold: max(rank(mask) for mask in quotes) for gold, quotes in masks.items()}


def recall(question: dict, ranks: dict[str, int], k: int) -> float:
    """Share of the needed passages in the top k; one alternative passage (gold_alt) is as good as all of them."""
    if any(ranks[g] <= k for g in question.get("gold_alt", [])):
        return 1.0
    return float(np.mean([ranks[g] <= k for g in question["gold"]]))


def metrics(question: dict, ranks: dict[str, int]) -> list[float]:
    """[Hit@1, Hit@5, Rec@5, All@5, All@10, MRR] of one question."""
    best = min(ranks.values())
    recall_5, recall_10 = recall(question, ranks, 5), recall(question, ranks, 10)
    return [best <= 1, best <= 5, recall_5, recall_5 == 1, recall_10 == 1, 1 / best if best <= 10 else 0.0]


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Compare every positive score with every negative one; a tie counts half."""
    wins = positive[:, None] > negative[None, :]
    ties = positive[:, None] == negative[None, :]
    return float(np.mean(wins + 0.5 * ties))


def report(name: str, scope: str, questions: list[dict], ranks: list[dict], top_scores: np.ndarray) -> None:
    """Print the metrics over all answerable questions and over parts of them."""
    answerable = np.array([bool(q["gold"]) for q in questions])
    slices = {"all": answerable}
    for field, value in (("split", "dev"), ("split", "test"), ("lang", "en"), ("lang", "de"), ("type", "amendment")):
        slices[f"{field}={value}"] = answerable & np.array([q[field] == value for q in questions])
    for label, chosen in slices.items():
        means = np.mean([metrics(q, r) for q, r, keep in zip(questions, ranks, chosen) if keep], axis=0)
        cells = " ".join(f"{mean:6.2f}" for mean in means)
        if label == "all":
            cells += f"{auroc(top_scores[answerable], top_scores[~answerable]):6.2f}"
        print(f"{name:8} {scope:10} {label:15} {chosen.sum():4} {cells}")


def refusal_rates(top: np.ndarray, complete: np.ndarray, answerable: np.ndarray, threshold: float) -> list[float]:
    """[needless, wrong, incomplete] if everything from the threshold on is answered; see the top of this file."""
    answered = top >= threshold
    return [float(np.mean(~answered[answerable])), float(np.mean(answered[~answerable])),
            float(np.mean((answered & ~complete)[answerable]))]


def thresholds(top: np.ndarray, answerable: np.ndarray) -> dict[str, float]:
    """balanced: fewest needless plus wrong answers; lenient: at most MAX_NEEDLESS refusals."""
    none_missing = np.ones_like(answerable)  # "incomplete" plays no role in the choice
    rates = {t: refusal_rates(top, none_missing, answerable, t)[:2] for t in np.unique(top)}
    return {"balanced": min(rates, key=lambda t: sum(rates[t])),
            "lenient": max(t for t, (needless, _) in rates.items() if needless <= MAX_NEEDLESS)}


def report_refusal(name: str, scope: str, questions: list[dict], ranks: list[dict], top: np.ndarray) -> None:
    """Choose the thresholds on dev and print the refusal rates on dev and test."""
    answerable = np.array([bool(q["gold"]) for q in questions])
    complete = np.array([bool(r) and recall(q, r, 5) == 1 for q, r in zip(questions, ranks)])
    dev = np.array([q["split"] == "dev" for q in questions])
    for label, threshold in thresholds(top[dev], answerable[dev]).items():
        rates = [refusal_rates(top[part], complete[part], answerable[part], threshold) for part in (dev, ~dev)]
        cells = "   ".join(" ".join(f"{v:9.2f}" for v in row) for row in rates)
        print(f"{name:8} {scope:10} {label:9} {threshold:9.3f}   {cells}")


def self_check() -> None:
    """Check the metrics on examples small enough to work out by hand."""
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


def score_runs(
    questions: list[dict], chunks: list[dict], scopes: dict[str, np.ndarray]
) -> dict[tuple[str, str], np.ndarray]:
    """(system, scope) -> scores; chunks outside the scope get minus infinity and are never found."""
    texts = [q["question"] for q in questions], [full_text(c) for c in chunks]
    runs = {}
    for name, scores in system_scores(*texts).items():
        for scope, allowed in scopes.items():
            runs[name, scope] = np.where(allowed, scores, -np.inf)
    if "--rerank" in sys.argv:
        runs["+rerank", "guessed"] = reranked(runs["bge-m3", "guessed"], *texts)
        runs["+lex+rer", "guessed"] = reranked(runs["+lexical", "guessed"], *texts)
    return runs


def print_reports(questions: list[dict], runs: dict[tuple, np.ndarray], ranks: dict[tuple, list[dict]]) -> None:
    """The retrieval table, then the refusal table."""
    print(f"\n{'system':8} {'chunks':10} {'questions':15} {'n':>4}  Hit@1  Hit@5  Rec@5  All@5 All@10    MRR AUROC")
    for run, scores in runs.items():
        report(*run, questions, ranks[run], scores.max(axis=1))
    print(f"\n{'':41}{'dev':>9} {'':22}{'test':>9}")
    print(f"{'system':8} {'chunks':10} {'threshold':20}" + "  ".join([" needless     wrong incomplete"] * 2))
    for run, scores in runs.items():
        report_refusal(*run, questions, ranks[run], scores.max(axis=1))


def write_ranks(questions: list[dict], ranks: dict[tuple, list[dict]]) -> None:
    """One line per system, scope and question, to look up which questions fail."""
    with OUT.open("w", encoding="utf-8") as f:
        for (name, scope), rows in ranks.items():
            for question, row in zip(questions, rows):
                record = {"model": name, "scope": scope, "id": question["id"], "ranks": row}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    """Score every question with every system, then compare the ranks of the gold passages."""
    self_check()
    chunks, questions = read_jsonl(CHUNKS), read_jsonl(QUESTIONS)
    masks = [gold_masks(q, chunks) for q in questions]
    in_programme = scope_mask(questions, chunks)
    for question, quotes_of, allowed in zip(questions, masks, in_programme):
        reachable = all(allowed[mask].any() for quotes in quotes_of.values() for mask in quotes)
        assert reachable, f"{question['id']}: gold out of scope"

    runs = score_runs(questions, chunks, scopes={
        "all": np.ones_like(in_programme),
        "guessed": np.array([[in_scope(q["question"], c) for c in chunks] for q in questions]),
        "programme": in_programme,
    })
    ranks = {run: [gold_ranks(row, mask) for row, mask in zip(scores, masks)] for run, scores in runs.items()}
    print_reports(questions, runs, ranks)
    write_ranks(questions, ranks)


if __name__ == "__main__":
    main()
