# From the regulations to the passages

The regulations are not in the repository. Three scripts download and prepare them; run them from the project root in
this order:

```sh
python scripts/download.py   # data/raw/        the published files
python scripts/extract.py    # data/processed/  <name>.txt and <name>.json
python scripts/chunk.py      # data/processed/  chunks.jsonl, the passages
```

`extract.py` needs LibreOffice for the one document that is published as `.doc`. On Ubuntu:
`sudo apt install libreoffice-writer`.

## 1. The documents: `metadata.csv`

| Column | Content |
|---|---|
| `file` | file name in `data/raw/`; without its ending it is the id of the document |
| `programme` | the programme, or `FIM (all master programmes)` and `FIM (all bachelor programmes)` for general rules |
| `doc_type` | `AStuPO` (general rules), `FStuPO` (rules of one programme) or `amendment` |
| `level` | `bachelor` or `master` |
| `version_date` | date of the version, `YYYY-MM-DD` |
| `language` | `de` for all documents |
| `url` | source |
| `amends_doc` | for an amendment: id of the document it changes, which can be another amendment |

## 2. Text: `extract.py`

It reads the lines of the PDF files, removes headers, footers and page numbers, repairs hyphens, writes tables as Markdown
and cuts the text at its `§` headings. The small raised sentence numbers become `[1]`, `[2]`, …; the answers cite them.
The change list of an amendment is cut into its numbered items, each with the `§` it changes.

A gap in the numbering of the sections is reported as `WARNING`.

## 3. Passages: `chunk.py`

A section of up to 1500 characters is one passage. A longer one is split at its paragraphs `(1)`, `(2)`, …, and a passage
of more than 1200 characters at sentences, list items or table rows (`split_text.py`).

One line of `chunks.jsonl`:

| Field | Content |
|---|---|
| `id` | `AStuPO_MSc_FIM#§ 4 Abs. 1 [2/4]`: document, reference, and which piece if the passage was split |
| `doc`, `doc_type`, `level`, `programme`, `version_date` | from `metadata.csv` |
| `section`, `ref` | `§ 4` and `§ 4 Abs. 1` |
| `amends` | for an item of an amendment: the section it changes |
| `text` | a header that names document and section, then the rule |
| `context` | quotes of the passages the text refers to (`references.py`); for an amendment also whom it applies to |
| `links` | ids of passages that have to be read together with this one (`amendments.py`) |

### Why links?

An amendment often says no more than "in § 20 Abs. 1 the number 40 is replaced by 70". Its last section says which
students it applies to. Alone, neither is an answer. `amendments.py` therefore links a rule to the item that changed it and
to the transition rule, for amendments since 2021. Older ones only concern students who have reached the last possible
semester.

## Add or update a document

1. Add or change its row in `metadata.csv`. For a new version, delete the old file in `data/raw/`, because existing files
   are not downloaded again.
2. Run the three scripts. Read the new `.txt` file and compare it with the PDF; layouts differ.
3. Run `python scripts/test_tables.py`, which looks for the words of all tables and adds up their totals.
4. Run `python scripts/review_questions.py`. It reports evaluation questions whose passage no longer exists.
5. For a new programme, also add its names to `scripts/programme.py`.

The search models only calculate new passages. Their caches are in `data/processed/embeddings/` and can be deleted at any
time.
