# Ask the FIM study regulations

An assistant that answers questions about the study and examination regulations of the Faculty of Computer Science and
Mathematics (FIM) at the University of Passau. It searches the published regulations, answers in the language of the
question and shows the passages the answer comes from, with the cited sentences marked. If the regulations do not answer
the question, it should say so instead of guessing.

![A question is asked, the cat walks along the shelf to the cited binder, and the cited sentences are marked](docs/demo.gif)

The regulations are only published in German and spread over many documents: general rules per degree, one regulation per
programme, and amendments that change single sentences of the others. The assistant covers 20 of them, for five
programmes: B.Sc. Informatik, B.Sc. Internet Computing, M.Sc. Informatik, M.Sc. Artificial Intelligence Engineering and
M.Sc. Mathematics.

> This is a student project, not a service of the university. The answers are written by a language model and can be
> wrong. Only the published regulations are binding.

## Try it

**With recorded answers.** This needs only Python, no packages, no GPU and no model. It shows the answers that Gemma 4
26B gave to 154 questions in the evaluation.

```sh
git clone https://github.com/erenalsan/uni-regs-assistant.git
cd uni-regs-assistant
python src/app.py --recorded
```

Then open http://127.0.0.1:8000.

**With your own questions.** Open [notebooks/demo.ipynb](notebooks/demo.ipynb) in Google Colab, choose a GPU and run all
cells. The notebook downloads the regulations and the models, starts the page and prints a temporary public link.

| GPU | Language model | Download |
|---|---|---|
| T4, free | Gemma 4 12B | about 12 GB |
| L4, needs compute units | Gemma 4 26B, fewer wrong answers | about 20 GB |

The answer appears while it is being written.

## How it works

```mermaid
flowchart LR
    A[Question] --> B[Choose the documents<br>of the programme]
    B --> C[Search<br>bge-m3]
    C --> D[Sort the best 10 again<br>bge-reranker-v2-m3]
    D --> E[Add linked<br>amendments]
    E --> F[Answer with citations<br>Gemma 4 26B]
```

- **Passages follow the law, not a character count.** The documents are cut at sections and paragraphs, and the sentence
  numbers stay in the text. That is why an answer can cite a single sentence.
- **Amendments come with the rule they change.** A passage is delivered together with the amendment that changed it and
  the transition rule that says to whom it applies. On the 14 questions about amendments, this raised the share with all
  needed passages in the top 5 from 0.50 to 0.79.
- **The programme narrows the search.** It is chosen on the page or recognised in the question.
- **The model may refuse.** It is told to say that the regulations do not cover a question instead of guessing.

The language model runs behind an OpenAI-compatible interface, so Ollama and llama.cpp both work. The web page is plain
HTML, CSS and JavaScript, served by the Python standard library.

## Results

The evaluation set has 224 questions in German and English, 164 answerable and 60 not. Choices were made on the 154 `dev`
questions; the 70 `test` questions are only reported.

**Finding the passages**: share of the answerable questions with all needed passages in the top 5.

| Search | dev | test |
|---|---|---|
| bge-m3 | 0.81 | 0.86 |
| **bge-m3 and reranker** | **0.86** | **0.92** |
| topk-embed-v1-small | 0.91 | 0.96 |
| Nemotron-3-Embed-8B | 0.88 | 0.94 |
| Nemotron-3-Embed-1B | 0.87 | 0.86 |

The last three are newer models, measured without the reranker. All of them beat bge-m3 alone, mostly on English questions
about the German text. None is clearly better than bge-m3 with the reranker on dev (topk: 7 questions better, 1 worse,
p = 0.07), so the assistant keeps it. It also runs without a GPU.

**Answering**: four models with the same prompts, 4-bit, on a Colab L4. Another model (Gemini) graded the answers against
a reference answer without seeing the model names. The last column needs no judge.

| Model | correct, dev | correct, test | wrong, dev | wrong, test | answered although not covered, dev / test |
|---|---|---|---|---|---|
| **Gemma 4 26B** | **0.80** | **0.78** | 0.03 | 0.04 | 0.02 / 0.00 |
| Gemma 4 E4B | 0.68 | 0.69 | 0.06 | 0.10 | 0.05 / 0.00 |
| Qwen 3.5 9B | 0.63 | 0.59 | 0.19 | 0.16 | 0.02 / 0.00 |
| Qwen 3.5 4B | 0.50 | 0.47 | 0.33 | 0.24 | 0.05 / 0.05 |

The rest was partly correct (a condition was missing) or refused.

The prompts were shortened afterwards to at most six passages. In a new, separately graded run on dev, Gemma 4 26B with
these prompts was correct on 0.73, partly correct on 0.17, wrong on 0.04 and refused 0.06 of the answerable questions. The
judge prompt was new, so this cannot be compared with the table. The final prompts were not checked on test.

Three ways to get better answers from the same model did not help on dev. Correct were 0.74 as it is, 0.73 with the
programme chosen by the student, 0.71 when the model thinks first and 0.73 when it checks its own answer. Thinking first
takes about ten times as long and gave no answer to 11 of 113 questions.

**On a free GPU.** Gemma 4 12B also fits on the free T4 of Colab. On dev it is correct as often as 26B (0.74), but wrong
twice as often (0.11 instead of 0.05). E4B reaches 0.59 there. The whole page runs on a T4, with the search models and 12B
in 12.9 of its 15.4 GB. In a short test, the first question took 38 seconds, because the search models were still loading.
A new question after that took 17 seconds with a long answer, and one whose search was already saved took 5.

**Why Colab?** The language models were compared on Colab, because my laptop has no dedicated GPU. On the laptop, 26B took
about two minutes per answer with the long prompts. The smaller E4B took about one minute, and about half a minute with
the short ones, plus the search (median of five questions).

All steps, including what did not help, are in [eval/results.md](eval/results.md).

### Limits

- The questions were drafted from the documents, so real questions will be harder. The test split was already seen in an
  early comparison of the search, so its numbers are optimistic too.
- A single judge graded the answers, and it is from the same family as the Gemma models.
- The test split has only 19 questions without an answer.
- Older full versions are missing: for students who started B.Sc. Informatik or Internet Computing before summer semester
  2025, only the transition rules can be found.

## Run it on your own computer

You need Python, LibreOffice (one regulation is a `.doc` file) and [Ollama](https://ollama.com). The preparation was
tested on Linux and on Colab, on Windows only with the PDF files. The whole page with the smaller model was not tried
locally yet.

```sh
pip install -r requirements.txt
python scripts/download.py      # the regulations from the university's website
python scripts/extract.py       # their text
python scripts/chunk.py         # the passages

OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

Ollama has to run with this longer context, so stop it first if it is already running. Then, in a second terminal:

```sh
ollama pull gemma4:e4b-it-qat   # the smaller model
LLM_MODEL=gemma4:e4b-it-qat python src/app.py
```

`LLM_URL` sets another server; the default is Ollama on this computer. `python src/test_app.py` runs the tests of the page
and needs no model.

## Documentation

- [Architecture](docs/architecture.md): the path of a question, the files, the server and the reasons behind the design
- [Data](docs/data.md): how the regulations become passages, and how to add a document
- [Evaluation](docs/evaluation.md): the questions, the metrics and how to measure again
- [Development](docs/development.md): setup, checks, conventions and common problems

## What is where

| Path | Content |
|---|---|
| [docs/](docs) | the documentation |
| [src/](src) | the assistant, its server and the web page |
| [scripts/](scripts) | download, text extraction, passages, search, prompt, evaluation |
| [eval/](eval) | questions, answers, verdicts and results |
| [notebooks/](notebooks) | the Colab demo and the comparisons of the models |
| [metadata.csv](metadata.csv) | the 20 documents with programme, date and source |

The cat on the shelf is Kadu. When he walks, he is a 3D double. The body is
[cat Walk](https://sketchfab.com/3d-models/cat-walk-fc6e597a81ce4dc291dcca6a9e6888ba) by Erina eka syaharani, CC BY 4.0,
with a new coat and new steps. The steps follow a real cat, traced from a video by
[Bishop, Pai and Schmitt (2008)](https://doi.org/10.1371/journal.pone.0003808), CC BY 2.5. The page uses the fonts
Barlow and Source Serif 4 under the SIL Open Font License.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the fonts and the 3D model of the cat, which keep the
licences named above, or the texts of the regulations, which come from the University of Passau.
