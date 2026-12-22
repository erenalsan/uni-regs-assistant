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
