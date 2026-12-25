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

## Step 4: amendments

12 more amendments (20 documents) and 8 more amendment questions, so these numbers are not comparable with the rows
above (184 questions, 14 of type `amendment`, bge-m3 dense). "Links" delivers a rule together with the amendment that
changed it and the transition rule that says whom it applies to.

| System | Chunks searched | dev Hit@1 | dev Hit@5 | dev All@5 | dev MRR | test All@5 | amendment All@5 | chars in top 5 |
|---|---|---|---|---|---|---|---|---|
| no links | all | 0.53 | 0.87 | 0.78 | 0.68 | 0.82 | 0.50 | 5156 |
| links | all | 0.56 | 0.89 | 0.81 | 0.71 | 0.84 | 0.79 | 7295 |
| no links | programme | 0.66 | 0.91 | 0.86 | 0.77 | 0.84 | 0.50 | 5121 |
| links | programme | 0.69 | 0.93 | 0.88 | 0.79 | 0.86 | 0.79 | 7162 |

Links cost about 40 % more text. The full texts of the older versions (B.Sc. Informatik and Internet Computing before
summer semester 2025) are not in the corpus; for those students only the transition rule can be found.

## Step 5: hybrid search, translation, reranker

Everything on top of bge-m3 dense with links. "guessed" searches the documents of the programme or level that the
question names (`scripts/programme.py`), or all documents if it names none; no programme was guessed wrongly on the 164
answerable questions, but for 82 of them the question names neither.

| System | Chunks searched | dev Hit@1 | dev All@5 | dev MRR | test Hit@1 | test All@5 | test MRR |
|---|---|---|---|---|---|---|---|
| bge-m3 | all | 0.56 | 0.81 | 0.71 | 0.51 | 0.84 | 0.67 |
| bge-m3 | guessed | 0.56 | 0.81 | 0.71 | 0.51 | 0.84 | 0.67 |
| + lexical weights | guessed | 0.57 | 0.83 | 0.72 | 0.55 | 0.86 | 0.70 |
| + question in German | guessed | 0.55 | 0.83 | 0.71 | 0.45 | 0.86 | 0.64 |
| + reranker, top 10 | guessed | 0.62 | 0.87 | 0.76 | 0.45 | 0.90 | 0.65 |
| bge-m3 | programme (known) | 0.69 | 0.88 | 0.79 | 0.73 | 0.86 | 0.80 |

Kept: the reranker on the top 10. Reranking 20 gives the same dev result for twice the time (about 16 s instead of 8 s
per question on a Ryzen 5 5500U). It finds more complete answers, but on test it put the right passage first less often.
Not kept: lexical weights and translation, at most 0.02 on dev. Rank fusion with BM25 made it clearly worse
(dev All@5 0.63 over all documents). int8 made the reranker only 1.6 times faster and changed its scores.
Knowing the programme helps about as much as the reranker, so the assistant should let the user choose it once.

## Step 6: refusing unanswerable questions

60 unanswerable questions instead of 20, most of the new ones close to the topic. The assistant answers if the top score
reaches a threshold chosen on dev: "balanced" makes the fewest errors, "lenient" refuses at most 5 % of the answerable
questions. Needless = answerable but refused, wrong = unanswerable but answered, incomplete = answered although a needed
passage is missing in the top 5. Chunks searched: guessed.

| System | Threshold | dev needless | dev wrong | dev incomplete | test needless | test wrong | test incomplete |
|---|---|---|---|---|---|---|---|
| bge-m3 | balanced, 0.633 | 0.21 | 0.12 | 0.13 | 0.22 | 0.11 | 0.12 |
| bge-m3 | lenient, 0.587 | 0.04 | 0.41 | 0.18 | 0.04 | 0.37 | 0.16 |
| + reranker | balanced, 0.225 | 0.11 | 0.10 | 0.11 | 0.16 | 0.11 | 0.04 |
| + reranker | lenient, 0.070 | 0.04 | 0.34 | 0.12 | 0.04 | 0.16 | 0.10 |

AUROC on all questions: 0.89 without, 0.95 with the reranker. The score alone is not enough. The lenient threshold plus a
language model that may say "not covered" is the better candidate; that still has to be measured. Test has only 19
unanswerable questions, so one question is 0.05. `scripts/eval_retrieval.py` prints reranker scores plus 1.

## Step 7: fixes to the passages

- An amendment with a single short item is linked together with its transition rule, and only the repeal of a whole
  regulation counts as a repeal.
- The items of a numbered list stay whole when they fit, so § 4 Abs. 1 of the general master's regulations keeps the
  English B2 and the German A1 requirement together.
- The signature blocks (Ausfertigung) are gone: 486 instead of 504 passages.
- "Abs. X und Y" and "Abs. X bis Y" are resolved.

| System | Chunks searched | dev Hit@1 | dev Hit@5 | dev All@5 | dev MRR | test Hit@1 | test Hit@5 | test All@5 | test MRR |
|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | guessed | 0.58 | 0.89 | 0.81 | 0.72 | 0.51 | 0.86 | 0.86 | 0.68 |
| + reranker, top 10 | guessed | 0.62 | 0.92 | 0.86 | 0.75 | 0.47 | 0.92 | 0.92 | 0.67 |
| + lexical weights and reranker | guessed | 0.62 | 0.91 | 0.86 | 0.75 | 0.47 | 0.92 | 0.92 | 0.67 |

The passages read better, but retrieval is the same as in step 5 within one or two questions (reranker dev All@5 0.87
before, test 0.90). Amendment questions stay at All@5 0.86 with the reranker. Lexical weights before the reranker do not
help, so they stay out.

| Threshold with reranker | dev needless | dev wrong | dev incomplete | test needless | test wrong | test incomplete |
|---|---|---|---|---|---|---|
| balanced, 0.558 | 0.19 | 0.02 | 0.11 | 0.27 | 0.05 | 0.04 |
| lenient, 0.068 | 0.04 | 0.34 | 0.12 | 0.04 | 0.21 | 0.08 |

The balanced threshold moved from 0.225 to 0.558 for about the same number of errors on dev: it is not stable.

## Step 8: comparing language models

Four models (4-bit, Ollama, Colab L4) answered all 224 questions from the prompts of commit cb7a1d7 (hash bb612c20). The
prompts were regenerated in step 7, which changed 114 of them; the answers were not repeated.

Gemini graded the 164 answerable questions against the reference answer and the rule text, without model names and in
shuffled order. Verdicts and reasons: `eval/answer_verdicts.jsonl`. Partly = a condition is missing, wrong = something
false that would mislead the student.

| Model | dev correct | dev partly | dev wrong | dev refused | test correct | test partly | test wrong | test refused |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B (MoE) | 0.80 | 0.12 | 0.03 | 0.05 | 0.78 | 0.14 | 0.04 | 0.04 |
| Gemma 4 E4B | 0.68 | 0.23 | 0.06 | 0.03 | 0.69 | 0.20 | 0.10 | 0.02 |
| Qwen 3.5 9B | 0.63 | 0.10 | 0.19 | 0.09 | 0.59 | 0.22 | 0.16 | 0.04 |
| Qwen 3.5 4B | 0.50 | 0.11 | 0.33 | 0.07 | 0.47 | 0.24 | 0.24 | 0.06 |

What can be counted without a judge (`scripts/eval_answers.py`), dev / test. "Refused" includes refusals in words without
the agreed NOT_COVERED; they are recognised by a pattern that also catches a few real answers.

| Model | refused although answerable | answered although unanswerable | refused in words | wrong language | no citation | citation of a missing passage | median seconds on L4 |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B (MoE) | 0.05 / 0.06 | 0.02 / 0.00 | 0.02 / 0.03 | 0.01 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.89 |
| Gemma 4 E4B | 0.04 / 0.02 | 0.05 / 0.00 | 0.02 / 0.00 | 0.00 / 0.00 | 0.01 / 0.00 | 0.00 / 0.00 | 1.33 |
| Qwen 3.5 9B | 0.09 / 0.06 | 0.02 / 0.00 | 0.04 / 0.01 | 0.00 / 0.02 | 0.00 / 0.00 | 0.00 / 0.00 | 3.44 |
| Qwen 3.5 4B | 0.05 / 0.02 | 0.05 / 0.05 | 0.17 / 0.10 | 0.00 / 0.00 | 0.00 / 0.02 | 0.00 / 0.02 | 2.36 |

Chosen on dev: Gemma 4 26B. It is correct more often than E4B (14 questions against 1, sign test p = 0.001); the
difference in wrong answers is too small to be certain. Both Qwen models mislead the student much more often. E4B is the
fallback if 26B is too slow on the laptop, which step 9 measures. Typical errors of E4B: rules that depend on when
the student started, and left-out conditions.

Refusing is left to the language model. Gemma 4 26B alone answered only 0.02 (dev) and 0.00 (test) of the unanswerable
questions, so `src/` does not use the lenient reranker threshold of step 7 (0.068) by default: it would needlessly refuse
up to another 4 % of the answerable questions. Test has only 19 unanswerable questions.

Limits: the judge, Gemini, is from the same family as the two Gemma models and may prefer their style, although it did
not see the model names. It is a single, strict judge; a sample of its verdicts was read against the reference answers,
and some "wrong" verdicts are debatable (q021, q087, q145). The questions were drafted from the documents, so real
questions will be harder.

## Step 9: speed on the laptop

Ryzen 5 5500U, 36 GB RAM, Windows 11 (balanced power plan, plugged in), llama.cpp build 12121 with Vulkan on the
integrated Radeon GPU. Google's QAT Q4_0 GGUF files, context 16384, no prompt cache. `scripts/speed_test.py` asks five dev
questions, spread evenly from the shortest to the longest prompt; each was asked once.

| Question | Prompt tokens (E4B) | E4B read s | E4B write s | E4B total s | 26B read s | 26B write s | 26B total s |
|---|---|---|---|---|---|---|---|
| q078 | 846 | 18.0 | 5.9 | 23.9 | 29.5 | 6.5 | 36.1 |
| q218 | 1456 | 20.1 | 2.7 | 22.8 | 59.6 | 4.0 | 63.6 |
| q125 | 2144 | 35.4 | 19.9 | 55.3 | 106.8 | 22.6 | 129.5 |
| q172 | 2754 | 55.9 | 2.1 | 58.1 | 156.0 | 3.4 | 159.4 |
| q175 | 5655 | 163.7 | 2.3 | 166.1 | 473.1 | 4.2 | 477.3 |
| median | | | | 55.3 | | | 129.5 |

The rule set beforehand: 26B if the median plus 8 s for the reranker is at most 60 s, otherwise E4B. 26B needs about
137 s, so the rule chooses Gemma 4 E4B. E4B itself needs about 63 s, slightly above the limit. By step 8 this costs
quality: correct 0.68 instead of 0.80 on dev, 0.69 instead of 0.78 on test.

Reading the prompt takes most of the time, so shorter prompts would help more than shorter answers.

Limits: five questions, one run each. Three of the five answers are refusals, which are short, so the writing time of
real answers is underestimated. The 8 s for the reranker were not measured again on Windows. Running on the CPU only was
not tried.

## Step 10: shorter prompts and the final model

Reading the prompt takes most of the time (step 9). A prompt has the 5 best passages plus all passages they link to: 6.7
on average, up to 14. Two shorter variants, on the dev questions:

- six: at most 6 passages; a quote is dropped if the passage it quotes is in the prompt anyway
- five: at most 5 passages, no quotes

Correctness is graded by Gemini as in step 8, blind and in shuffled order, on the 113 answerable dev questions. The judge
script and the prompts are new, so the numbers cannot be compared with step 8. Seconds: median of the five questions of
step 9 with E4B on the laptop, without the reranker.

| E4B, dev | correct | partly | wrong | refused | median s | longest s |
|---|---|---|---|---|---|---|
| no limit | 0.60 | 0.25 | 0.12 | 0.04 | 55 | 166 |
| six | 0.63 | 0.24 | 0.09 | 0.04 | 27 | 49 |
| five | 0.63 | 0.21 | 0.07 | 0.09 | 23 | 30 |

Chosen: six. No loss of correctness was found (8 questions better, 5 worse, p = 0.58); five refuses twice as many
answerable questions.

A second run compared both Gemma models on the six prompts, with and without one more rule: "State every condition,
deadline and exception from the passages that matters for the question."

| Six passages, dev | correct | partly | wrong | refused |
|---|---|---|---|---|
| E4B | 0.61 | 0.26 | 0.09 | 0.04 |
| E4B + rule | 0.59 | 0.26 | 0.10 | 0.05 |
| 26B | 0.73 | 0.17 | 0.04 | 0.06 |
| 26B + rule | 0.76 | 0.09 | 0.10 | 0.05 |

26B is better than E4B (19 questions against 6, p = 0.015). The rule stays out: with 26B it fills gaps, but wrong answers
rise from 5 to 11 (p = 0.07).

Chosen: Gemma 4 26B on a Colab L4. The 60 second rule of step 9 was for the laptop, where 26B stays too slow; E4B with the
six prompts is the option for running everything locally.

Limits: one strict judge from the same family as the models. E4B was run twice on the six prompts and its verdict changed
on 5 of the 113 questions, so differences of a few questions mean nothing. About 38 of the "no limit" answers were
produced on the CPU of Colab instead of the GPU. The variants were chosen on dev and not checked on test.

Not tried yet: dropping linked amendments first when cutting to 6 passages. All needed passages are then in 100 instead of
98 of the 113 prompts, but answers for students who started earlier may suffer. Prompts: `eval/variants/colab_58.jsonl`.

Files in `eval/variants/`: `colab_<n>.jsonl` are the prompts, `answers_<n>_<model>.jsonl` the answers and
`verdicts_<n>.jsonl` the verdicts, where <n> is the number of prompts of the run.

## Step 11: newer embedding models

Three models from the German retrieval leaderboard (RTEB German) and its neighbourhood, on the passages of step 7 and a
Colab L4 (`notebooks/compare_embeddings.ipynb`). topk-embed-v1-small keeps one vector per token, the others one per text.
Chunks searched: guessed. Seconds and memory are rough; the memory includes encoding the passages.

| System | dev Hit@1 | dev All@5 | dev MRR | test Hit@1 | test All@5 | test MRR | All@5 en | All@5 de | ms per question | GPU GB |
|---|---|---|---|---|---|---|---|---|---|---|
| bge-m3 | 0.58 | 0.81 | 0.72 | 0.51 | 0.86 | 0.68 | 0.75 | 0.94 | – | – |
| bge-m3 + reranker | 0.62 | 0.86 | 0.75 | 0.47 | 0.92 | 0.67 | 0.84 | 0.94 | – | – |
| topk-embed-v1-small | 0.65 | 0.91 | 0.80 | 0.57 | 0.96 | 0.75 | 0.93 | 0.92 | 135 | 6.3 |
| topk-embed-v1-small + reranker | 0.62 | 0.87 | 0.77 | 0.51 | 0.98 | 0.72 | 0.89 | 0.92 | | |
| Nemotron-3-Embed-8B | 0.61 | 0.88 | 0.77 | 0.63 | 0.94 | 0.79 | 0.89 | 0.92 | 76 | 16.6 |
| Nemotron-3-Embed-8B + reranker | 0.63 | 0.88 | 0.77 | 0.49 | 0.96 | 0.71 | 0.89 | 0.92 | | |
| Nemotron-3-Embed-1B | 0.58 | 0.87 | 0.75 | 0.55 | 0.86 | 0.71 | 0.84 | 0.90 | 24 | 2.6 |
| Nemotron-3-Embed-1B + reranker | 0.63 | 0.88 | 0.77 | 0.49 | 0.98 | 0.71 | 0.90 | 0.92 | | |

Dev questions with all needed passages in the top 5, "better" only with the new model, "worse" only with the old system:

| New model | against bge-m3 | against bge-m3 + reranker (the assistant) |
|---|---|---|
| topk-embed-v1-small | 13 better, 1 worse, p < 0.01 | 7 better, 1 worse, p = 0.07 |
| Nemotron-3-Embed-8B | 10 better, 1 worse, p = 0.01 | 5 better, 2 worse, p = 0.45 |
| Nemotron-3-Embed-1B | 8 better, 1 worse, p = 0.04 | 3 better, 2 worse, p = 1.00 |

As a search on their own, all three are better than bge-m3, and the gain is in the English questions. The reranker already
makes up for most of it, and it makes topk worse on dev.

Kept: bge-m3 with the reranker. The rule set before the run was p < 0.05 and room next to Gemma 4 26B on the same GPU.
topk without the reranker comes closest, but misses the first condition; the second was not measured. It also needs a GPU,
while bge-m3 runs without one. The comparison of a new model without the reranker against the assistant was added after the
first results were seen.

What topk could gain in answers: of the 7 dev questions where only it finds everything, Gemma 4 26B already answers 2
correctly with the present search, 4 partly, and refuses 1. That is at most 5 of 113 questions, and the answers with topk
were not measured. It is the first candidate if the search is changed.

## Step 12: choosing the programme, thinking first, checking the answer

Can the assistant answer better without a new model? Four ways on the dev questions, Gemma 4 26B on a Colab L4 with the
six prompts of step 10 (`scripts/compare_answers.py`):

- today: the programme is guessed from the question, the model answers at once
- programme: the student has chosen the programme on the page
- thorough: programme, and the model thinks before it answers (at most 4000 tokens)
- checked: programme, and the model checks its answer against the passages in a second step

Graded by Gemini as in step 10, blind and in shuffled order, on the 113 answerable dev questions. The judge saw the
passages of both searches. "No answer" means that no finished answer was saved, most likely because the thoughts used up
all tokens; the reason itself was not saved.

| Dev | correct | partly | wrong | refused | no answer | answered although not covered (41) | median s |
|---|---|---|---|---|---|---|---|
| today | 0.74 | 0.15 | 0.04 | 0.06 | 0.00 | 1 | 1.7 |
| programme | 0.73 | 0.14 | 0.06 | 0.06 | 0.00 | 0 | 1.6 |
| thorough | 0.71 | 0.11 | 0.04 | 0.05 | 0.10 | 0 | about 16 |
| checked | 0.73 | 0.15 | 0.05 | 0.07 | 0.00 | 0 | about 5 |

Correct answers against "today": programme 5 better, 6 worse (p = 1.00); thorough 8 better, 12 worse (p = 0.50); checked
4 better, 6 worse (p = 0.75).

Kept: today's way. No other way gives more correct answers.

- **Programme**: all needed passages are in 103 instead of 98 of the 113 prompts and none is lost, but the answers do not
  get better. Choosing it stays possible. A passage that was split into parts counts as found with any part.
- **Thorough**: 11 of the 113 questions got no answer. On the other 102 it is correct on 80 and "programme" on 76, too
  small a difference to tell from chance.
  The page had offered it as a choice; the choice was removed.
- **Checked**: the second step changes the verdict of 3 answers, and none becomes correct.

Why answers fail, for "programme": of the 30 that are not fully correct, 7 lack a needed passage and 23 have all of them.
Most of the 23 leave out a condition. Others miss that a rule applies only to some students, or cannot connect a
reference such as "the module group of § 4 Abs. 3 Nr. 5" with the name in the question.

How reliable is this? A second grading of the same 327 answers in another order changed 3 verdicts and no conclusion. 47
questions were answered twice by "thorough"; 38 and 37 of these answers are correct.

Limits: one judge from the same family as the model. After a restart two runs worked at the same time, so most
"thorough" and all "checked" answers exist twice; the first one counts, which was decided before grading. The time of
"thorough" is therefore from the 43 answers before the restart, the one of "checked" is too high. Not checked on test.

Files in `eval/variants/`: `prompts_options.jsonl`, `answers_options.jsonl` (first answers only),
`verdicts_options.jsonl` and `verdicts_options_second.jsonl` (the second grading, with the repeated "thorough" answers).

## Step 13: sentences the answer should have mentioned

The most frequent fault is a missing condition. Telling the model to state every condition made more answers wrong
(step 10). So here the model does not write the condition: in a second step it picks up to three sentences of the
passages that the answer leaves out, and the program shows them word for word below the answer ("Also check"), for
English questions with a translation by the model (`python scripts/compare_answers.py ask notes`).

The rule was set before the run: keep it if there are clearly more correct answers (p < 0.05), at most a third of the
sentences is needless, and no translation misleads.

| Dev, 154 questions | |
|---|---|
| answers that got sentences | 31, with 34 sentences |
| answers that became fully correct | 2 |
| answers that became wrong | 2 |
| sentences: needed / useful / needless | 4 / 6 / 24 |
| translations that mislead | 0 of 22 |
| additional time, median | 1.3 s |

Not kept. Most sentences repeat what the answer already says, and most of the incomplete answers got none or the wrong
one. Two sentences even mislead, because they belong to another case, for example the 4 weeks of one kind of module shown
as if they applied to every portfolio exam. Copying the text word for word does not protect against that.

Graded by Gemini, answers blind and in shuffled order. A second grading agrees on every answer and gives 5 / 6 / 23 for
the sentences. Files: `answers_options.jsonl` (way `notes`) and `verdicts_notes.jsonl`.

## Step 14: a model for the free GPU of Colab

Gemma 4 26B needs an L4, which costs compute units. Gemma 4 12B (7 GB, `gemma4:12b-it-qat`) and E4B (6 GB) also fit on
the free T4. Both answered the 154 dev questions there with today's prompts (`colab_154.jsonl`,
`notebooks/compare_llms.ipynb`). The answers of 26B are those of step 12 ("today"), from an L4. Gemini graded all three
together, blind and in shuffled order.

| Dev | correct | partly | wrong | refused | answered although not covered (41) | median s |
|---|---|---|---|---|---|---|
| E4B | 0.59 | 0.25 | 0.12 | 0.04 | 2 | 1.9 (T4) |
| 12B | 0.74 | 0.09 | 0.11 | 0.06 | 1 | 5.7 (T4) |
| 26B | 0.74 | 0.14 | 0.05 | 0.06 | 1 | 1.7 (L4) |

- 12B against E4B: 23 questions only 12B answers correctly, 6 only E4B (p = 0.002), and not more wrong answers. The rule
  set before the run was p < 0.05 and not more wrong answers, so 12B is the choice for the free T4.
- 12B against 26B: as many correct answers (8 questions better, 8 worse), but 12 instead of 6 wrong ones (p = 0.15; in a
  second grading 13 instead of 5, p = 0.04). 26B stays the default.

The second grading, in another order, changed 6 of 335 verdicts and none of these decisions.

The whole page on a T4 with 12B (`notebooks/demo.ipynb`): the search models fit next to it, 12.9 of 15.4 GB are used. Three
questions, one run: 38 s for the first one, which waits for the search models, 5 s with a saved search and 17 s for a new
question with a long answer.

Not measured: the bigger models Gemma 4 31B, Qwen 3.8 27B and Qwen4 35B, because no G4 or A100 was available. The notebook
is prepared for them and skips finished models.

Files in `eval/variants/`: `answers_154_<model>.jsonl`, `verdicts_154.jsonl` and `verdicts_154_second.jsonl`.
