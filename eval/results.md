# Retrieval results by step

Tuned on `dev` (107 answerable questions), `test` (49) is only reported. The questions were drafted from the documents
themselves and the test split was already seen in the first comparison, so treat both as optimistic.
"all" searches every document, "programme" assumes the asker's programme is known.

| Step | System | Chunks searched | Hit@1 | Hit@5 | All@5 | MRR | AUROC | test All@5 | amendment All@5 |
|---|---|---|---|---|---|---|---|---|---|
| 1 eval fixed | bm25 | all | 0.20 | 0.46 | 0.41 | 0.30 | 0.76 | 0.37 | 0.20 |
| 1 eval fixed | e5-base | all | 0.44 | 0.81 | 0.76 | 0.60 | 0.79 | 0.71 | 0.20 |
| 1 eval fixed | bge-m3 | all | 0.55 | 0.89 | 0.83 | 0.71 | 0.89 | 0.86 | 0.20 |
| 1 eval fixed | bge-m3 | programme | 0.72 | 0.96 | 0.90 | 0.82 | 0.91 | 0.94 | 0.20 |
| 2 tables, preamble | bge-m3 | all | 0.57 | 0.90 | 0.83 | 0.72 | 0.89 | 0.86 | 0.20 |
| 2 tables, preamble | bge-m3 | programme | 0.72 | 0.96 | 0.92 | 0.82 | 0.91 | 0.94 | 0.20 |
| 3 chunks ≤ 1200 chars | bge-m3 | all | dev 0.52 | dev 0.87 | dev 0.79 | dev 0.68 | – | 0.84 | – |

From step 3 on a split passage only counts as found when the chunk with the answering quote is found, so "top 5" is
stricter and holds less text. With an equal text budget (complete answers, bge-m3, all documents):

| Budget | dev before | dev after | test before | test after |
|---|---|---|---|---|
| 3000 chars | 0.64 | 0.65 | 0.74 | 0.76 |
| 5000 chars | 0.75 | 0.76 | 0.82 | 0.82 |
| 8000 chars | 0.85 | 0.84 | 0.86 | 0.90 |

Quoting the referenced passages in the embedded text: dev All@5 0.77 -> 0.79, test 0.88 -> 0.84. Kept for the dev gain,
but the difference is only a few questions.
