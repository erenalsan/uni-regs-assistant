# Evaluation

How the numbers in the README were measured, and how to measure again. All results, step by step and with what did not
help, are in [eval/results.md](../eval/results.md).

## Rules

- Choices are made on the 154 `dev` questions. The 70 `test` questions are only reported.
- The rule for keeping a change is set before the run.
- Changes that did not help are recorded too.

## The questions: `eval/questions_draft.jsonl`

224 questions, 135 in English and 89 in German. 164 can be answered from the documents, 60 cannot.

| Field | Content |
|---|---|
| `id`, `lang`, `split` | `q001`, `en` or `de`, `dev` or `test` |
| `programme` | the programme of the student who asks |
| `type` | `factual`, `table`, `amendment`, `programme` or `unanswerable` |
| `question`, `answer` | the question and the reference answer |
| `gold` | the passages an answer needs, as `document#reference`; empty if the documents do not answer it |
| `gold_alt` | passages that answer the question on their own as well |
| `evidence` | the sentences that matter if a passage is split into several pieces |

`python scripts/review_questions.py` checks the file and writes `eval/review.md`, where every question stands next to its
passages.

## Measure the search

```sh
python scripts/eval_retrieval.py            # keyword search and bge-m3
python scripts/eval_retrieval.py --rerank   # also with the reranker
```

The most important number is **All@5**: the share of the questions for which every needed passage is among the first five.
Only then can the answer be complete. The other metrics are explained at the top of the script.

Other embedding models are compared in [compare_embeddings.ipynb](../notebooks/compare_embeddings.ipynb).

## Measure the answers

1. `python scripts/export_prompts.py --dev-only` writes the prompts to `eval/prompts.jsonl`. This replaces the prompts of
   all 224 questions in the repository.
2. [compare_llms.ipynb](../notebooks/compare_llms.ipynb) lets the models answer them on Colab.
3. `python scripts/eval_answers.py <folder with the answers> --prompts eval/prompts.jsonl` counts what needs no judge:
   refusals, missing or impossible citations, wrong language. It also writes all answers side by side to
   `eval/answers_review.md`.
4. A language model (Gemini) graded the answers against the reference answer, without model names and in shuffled order.
   This was done outside the repository; only the verdicts are saved here.

| Verdict | Meaning |
|---|---|
| correct | nothing important is missing or false |
| partly | a condition is missing |
| wrong | something false that would mislead the student |
| refused | the model says that the rules do not cover the question, although they do |

[compare_answers.ipynb](../notebooks/compare_answers.ipynb) compares ways to answer with the same model, such as thinking
first. With `RUN = "test"` it is prepared for the final measurement on the test questions, which has not been done yet.

## Speed on your own computer

`scripts/speed_test.py` sends five prompts to a running llama.cpp server. Start the server in one terminal:

```sh
llama-server -hf google/gemma-4-E4B-it-qat-q4_0-gguf -hff gemma-4-E4B_q4_0-it.gguf --no-mmproj -c 16384 -np 1 --port 8080
```

Then run `python scripts/speed_test.py` in a second one. For the 26B model use
`-hf google/gemma-4-26B-A4B-it-qat-q4_0-gguf -hff gemma-4-26B_q4_0-it.gguf`.

## Files in `eval/`

| File | Content |
|---|---|
| `questions_draft.jsonl` | the questions |
| `results.md` | all results |
| `review.md` | the questions with their passages, for reading |
| `prompts.jsonl` | the long prompts of all 224 questions, before they were shortened in step 10 |
| `answer_verdicts.jsonl` | verdicts of the first comparison of four models (step 8) |
| `retrieval_ranks.jsonl` | the rank of every needed passage, per system |
| `variants/colab_<n>.jsonl` | prompts of a later run, `<n>` is their number |
| `variants/answers_<n>_<model>.jsonl` | the answers to them |
| `variants/verdicts_<n>.jsonl` | the verdicts |
| `variants/*_options.jsonl` | prompts, answers and verdicts of the ways to answer (steps 12 and 13) |
| `variants/verdicts_notes.jsonl` | verdicts of the added sentences (step 13) |
| `variants/*_second.jsonl` | a second grading in another order |

The page shows recorded answers from `variants/answers_308_26b.jsonl` and `variants/colab_308.jsonl`. Do not move them.
