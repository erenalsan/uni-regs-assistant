# Architecture

How a question becomes an answer, which file does what, and why it is built this way.

## The path of a question

```mermaid
sequenceDiagram
    participant P as Page (page.js)
    participant S as Server (app.py)
    participant A as assistant.py
    participant R as search.py
    participant M as Language model
    P->>S: POST /ask {question, programme, id}
    S->>A: answer()
    A->>R: search() and best_passages()
    R-->>A: up to 6 passages
    A->>M: rules, passages, question
    loop every 0.4 s until the reply
        P->>S: GET /draft?id
        S-->>P: passages, then the unfinished answer
    end
    M-->>A: complete answer
    A-->>S: answer, passages, searched documents
    S-->>P: reply
```

1. **Choose the documents.** `programme.in_scope()` keeps the regulations of the chosen programme plus the general rules
   of its level. Without a choice it looks for a programme or degree in the question. If the question names none, or more
   than one, all documents are searched.
2. **Search.** `bge_m3.scores()` compares the meaning of the question with every passage.
3. **Rerank.** The ten best passages are read again together with the question by a second, slower model
   (`rerank.rerank_scores()`).
4. **Add linked passages.** The five best passages bring the amendments and transition rules they have to be read with, up
   to six passages in all (`search.best_passages()`).
5. **Write the prompt.** `prompt.prompt_messages()` numbers the passages `[P1]`, `[P2]`, … and adds the rules. The rules
   ask for citations and for the marker `NOT_COVERED` if the passages do not answer the question.
6. **Answer.** `assistant.ask_model()` sends the prompt to the language model and reads the answer piece by piece.
7. **Show it.** `assistant.result()` removes the marker, names the passages and splits their text into lines. The page
   turns `[P2, S3]` into a link and marks sentence 3 of that passage.

## Files

### `src/`: the application

| File | Task |
|---|---|
| `app.py` | web server: files of the page, questions, drafts, recorded answers |
| `assistant.py` | search, language model and reply for one question |
| `page/page.js`, `style.css`, `index.html` | the page, without a framework or a build step |
| `test_app.py` | tests that need no model |

### `scripts/`: shared modules

The application and the evaluation use the same modules, so what is measured is what runs.

| File | Task |
|---|---|
| `common.py` | paths, reading and writing of the data files |
| `programme.py` | recognises the programme in a question, decides which documents apply |
| `search.py` | search, reranking and linked passages |
| `bge_m3.py`, `rerank.py` | the two search models and their caches |
| `prompt.py` | rules and format of the prompt, marker of a refusal |
| `translate.py` | tells English from German; its translation is only used in the evaluation |

The other scripts are run by hand. They are described in [data.md](data.md) and [evaluation.md](evaluation.md).

## The server

It listens on `127.0.0.1:8000`, so only this computer can reach it unless a tunnel is opened.

| Request | Reply |
|---|---|
| `GET /` and other files | the files in `src/page/` |
| `GET /info` | programmes, documents on the shelf, suggested questions, and whether the answers are recorded |
| `POST /ask` | body `{"question", "programme", "id"}`; `programme` and `id` may be missing |
| `GET /draft?<id>` | the unfinished reply to the running question with this id: first only the passages, then also the text; `{}` before and after |

A reply to `/ask`:

```json
{
  "covered": true,
  "answer": "The thesis takes six months [P1, S2].",
  "passages": [
    {
      "number": 1,
      "doc": "AStuPO_MSc_FIM",
      "ref": "§ 5",
      "label": "§ 5 AStuPO",
      "document": "AStuPO Master",
      "title": "…",
      "part": "",
      "lines": ["[1] …", "[2] …"],
      "quotes": ["Abs. 3: …"],
      "url": "https://…"
    }
  ],
  "searched": ["AStuPO_MSc_FIM", "…"]
}
```

The content of this example is made up. Errors have the form `{"error": "a sentence for the user"}`:

| Status | Meaning |
|---|---|
| 400 | the request is unreadable, empty or too long, names an unknown programme, or has no recorded answer |
| 404 | `POST` to another address |
| 502 | the language model is not reachable or sent something unusable |
| 500 | anything else; the cause is in the log of the server |

Questions are answered one at a time, because there is one GPU and the caches of the search are files. The page and the
drafts are served meanwhile.

## Settings

| Setting | Where | Default |
|---|---|---|
| `LLM_URL` | environment variable | `http://127.0.0.1:11434/v1/chat/completions` (Ollama) |
| `LLM_MODEL` | environment variable | `gemma4:26b-a4b-it-qat` |
| `CUDA_VISIBLE_DEVICES=""` | environment variable of PyTorch | not set; the empty value moves the search models to the CPU |
| `PORT`, `MAX_QUESTION` | `src/app.py` | 8000, 500 characters |
| `RERANKED`, `PASSAGES`, `MAX_PASSAGES` | `scripts/search.py` | 10, 5, 6 |
| `ANSWER_TOKENS` | `src/assistant.py` | 600 |

The language model needs a context of 16384 tokens. In Ollama this is set with `OLLAMA_CONTEXT_LENGTH=16384`.

## Decisions

The numbers behind these decisions are in [eval/results.md](../eval/results.md).

- **Passages are legal units.** A section or paragraph is what people cite, and its sentence numbers make it possible to
  mark a single sentence.
- **Amendments are linked, not merged.** Whether the old or the new rule applies depends on when a student started. The
  model gets both and the transition rule.
- **The model decides whether to refuse.** A threshold on the search score was not stable and would have refused
  answerable questions.
- **bge-m3 with a reranker instead of a newer embedding model.** The best newer one found more, but the difference to the
  present search was not significant, and it needs a GPU.
- **Polling instead of a stream.** The page asks for the draft every 0.4 seconds because the temporary Cloudflare tunnels
  of the demo do not support server-sent events.
- **An unfinished answer is never kept.** If the model stops early, the draft disappears and an error is shown, because a
  condition could be missing. A refusal is not shown before it is complete.
- **No web framework.** The recorded mode runs with nothing but Python.

## Security

- Text from the model and the regulations is inserted as text, never as HTML.
- A Content Security Policy only allows files from the server itself.
- Length and content of a request are checked before it is used.
- There is no login and no limit on the number of questions. The server is made for one computer or a short demo, not for
  a public website.
