# Development

## Setup

The recorded answers need only Python:

```sh
python src/app.py --recorded
```

Everything else needs the packages, and `extract.py` also needs LibreOffice:

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then prepare the passages as described in [data.md](data.md).

## Checks

| Command | Checks | Needs |
|---|---|---|
| `python src/test_app.py` | replies, errors, drafts, recorded answers, server | only Python |
| `python scripts/programme.py` | recognising the programme | only Python |
| `python scripts/references.py` | resolving references such as "Abs. 1 Satz 2" | only Python |
| `python scripts/split_text.py` | splitting long passages | only Python |
| `python scripts/amendments.py` | linking amendments | only Python |
| `python scripts/prompt.py` | dropping repeated quotes | only Python |
| `python scripts/eval_answers.py --self-check` | refusals, citations, language | only Python |
| `python scripts/test_extract.py` | headers and page numbers | pymupdf |
| `python scripts/test_tables.py` | tables against the PDF files | pymupdf, prepared data |
| `uvx ruff check` | style, settings in `pyproject.toml` | [uv](https://docs.astral.sh/uv/) |

A check without output has passed. There are no automatic tests of the page in a browser; look at it in the recorded mode
after a change, also at phone width.

## Conventions

- Comments and names are in English, the page too. Answers have the language of the question.
- Functions stay under about 25 lines, lines under 120 characters. Every function that is not obvious says in one
  sentence what it returns.
- Comments give the reason, not a repetition of the code. `shortcut:` marks a known limit and when to remove it.
- Heavy packages are imported inside the functions that need them, so the recorded mode works without them.
- After a change in `search.py`, `prompt.py`, `programme.py` or the preparation of the passages, the numbers in
  `eval/results.md` no longer describe the code. Measure again on the `dev` questions.

## The page

`page.js` is one file with sections: answer and passages, shelf, reply, question field, cat, asking. The page starts in
`start()` and a question goes through `ask()`. Yellow marks only what an answer cites.

The pictures of the cat are in `src/page/kadu/`. Sitting, he is an SVG in `index.html` with a picture for each part.
Walking, he is `walk.webp`, a sheet of 6 × 6 pictures with one stride, which `walkTo()` moves along the shelf. In
`tap.webp`, 5 × 3 pictures, he hits a binder with his paw; `playWith()` shows them after the walk. With "reduced motion" in
the settings of the system, nothing moves.

Behind the shelf is Passau: `town.svg` with the fortress, St. Stephen's Cathedral and the town hall tower, and in
`index.html` the three rivers, which flow while a question is answered. Both only use shades of the wall, so that the cat,
the binders and the cited text stand out.

## Notebooks

| Notebook | Purpose | GPU on Colab |
|---|---|---|
| `demo.ipynb` | the page with a public link | free T4, or L4 |
| `compare_llms.ipynb` | language models on the same prompts | T4 for small models, L4 or more |
| `compare_answers.ipynb` | ways to answer with one model | L4 |
| `compare_embeddings.ipynb` | embedding models | L4 |

Some helper functions appear in several notebooks, because a notebook has to run before the repository is on the machine.

## Common problems

| Problem | Cause |
|---|---|
| `chunks.jsonl` not found | the passages are not prepared, see [data.md](data.md) |
| "The language model is not reachable" | Ollama is not running, or `LLM_URL` is wrong |
| "The language model server refused the request (status 404)" | the model is not downloaded: `ollama pull <model>` |
| the first question takes long | the search models are loaded and all passages calculated once |
| `conversion failed … (is LibreOffice installed?)` | `soffice` is not installed or not in the `PATH` |
| "This preview only has recorded answers" | the server runs with `--recorded`; choose a suggested question |
| no public link on Colab | run the cell with the tunnel again; the links are temporary |
