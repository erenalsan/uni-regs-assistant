"""Answer one question about the study regulations: search passages, ask the language model, name the sources.

Search and prompt are the ones measured in eval/results.md, so this file reuses the code in scripts/.
The language model is any server with the OpenAI chat interface (Ollama, llama-server), set by two environment variables:
    LLM_URL    default http://127.0.0.1:11434/v1/chat/completions
    LLM_MODEL  default gemma4:26b-a4b-it-qat
"""

import csv
import functools
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_answers import REFUSAL_RE  # noqa: E402
from programme import in_scope  # noqa: E402

LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:11434/v1/chat/completions")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemma4:26b-a4b-it-qat")
# With thinking, the limit includes the thoughts. More would last longer than the tunnel of the demo waits (100 s).
ANSWER_TOKENS, THINKING_TOKENS = 600, 4000

# a line below a passage that quotes another one: "§ 4 Abs. 3: ...", or says to whom an amendment applies
QUOTE_RE = re.compile(r"Geltung: |(?:§ \S+(?: (?:Abs|Nr)\. \S+)*|Abs\. \S+)[^:\n]{0,40}: ")


class ModelError(Exception):
    """The language model did not give a usable answer; the message is shown to the user."""


@functools.cache
def documents() -> dict[str, dict]:
    """File name without ending -> its row in metadata.csv."""
    with (ROOT / "metadata.csv").open(encoding="utf-8", newline="") as f:
        return {Path(row["file"]).stem: row for row in csv.DictReader(f)}


def document_names(doc: dict) -> tuple[str, str]:
    """(short name for a citation, full name), for example ("AStuPO", "AStuPO Master")."""
    if doc["doc_type"] == "amendment":
        date = ".".join(reversed(doc["version_date"].split("-")))
        amended = document_names(documents()[doc["amends_doc"]])[1]
        return f"Änderung vom {date}", f"Änderungssatzung vom {date} zur {amended}"
    scope = doc["level"].capitalize() if doc["doc_type"] == "AStuPO" else doc["programme"]
    return doc["doc_type"], f"{doc['doc_type']} {scope}"


def regulation_of(stem: str) -> str:
    """The regulation a document belongs to; an amendment can also change another amendment."""
    amended = documents()[stem]["amends_doc"]
    return regulation_of(amended) if amended else stem


def shelf() -> list[dict]:
    """All documents in the order of the page's shelf: every regulation, followed by its amendments."""
    rows = documents()
    regulations = [stem for stem in rows if regulation_of(stem) == stem]
    entries = []
    for group, base in enumerate(regulations):
        amendments = [stem for stem in rows if stem != base and regulation_of(stem) == base]
        for stem in [base, *sorted(amendments, key=lambda s: rows[s]["version_date"])]:
            short, name = document_names(rows[stem])
            is_amendment = stem != base
            entries.append({
                "id": stem, "group": group, "amendment": is_amendment, "name": name, "url": rows[stem]["url"],
                "spine": short.removeprefix("Änderung vom ") if is_amendment else name.removeprefix("FStuPO "),
                "programme": rows[stem]["programme"], "level": rows[stem]["level"],
            })
    return entries


def passage_view(number: int, chunk_id: str, text: str) -> dict:
    """What the page shows of a passage; number is the 2 in the citation [P2]."""
    stem, _, ref = chunk_id.partition("#")
    ref, _, part = ref.partition(" [")  # "§ 4 Abs. 1 [2/4]" is the second of four pieces
    short, full = document_names(documents()[stem])
    header, *lines = text.split("\n")
    end = len(lines)
    while end > 1 and QUOTE_RE.match(lines[end - 1]):
        end -= 1
    return {
        "number": number, "doc": stem, "ref": ref, "label": f"{ref} {short}", "document": full,
        "title": header.partition(f" – {ref}")[2].strip(), "part": part.rstrip("]"),
        "lines": lines[:end], "quotes": lines[end:], "url": documents()[stem]["url"],
    }


def tell_apart(views: list[dict]) -> None:
    """Passages with the same label get the full document name, pieces of one passage also their part."""
    for detail in (lambda view: f"{view['ref']} {view['document']}",
                   lambda view: f"{view['label']}, part {view['part'].partition('/')[0]}"):
        counts = Counter(view["label"] for view in views)
        for view in views:
            if counts[view["label"]] > 1:
                view["label"] = detail(view)


def result(answer: str, passages: list[tuple[str, str]]) -> dict:
    """The reply to the page. passages are (chunk id, text) in the order of the prompt."""
    views = [passage_view(number, *passage) for number, passage in enumerate(passages, 1)]
    tell_apart(views)
    refusal = REFUSAL_RE.match(answer)
    return {
        "covered": not refusal,
        "answer": answer[refusal.end():].lstrip(" .:*_\n") if refusal else answer,
        "passages": views,
    }


@functools.cache
def load_chunks() -> tuple[list[dict], list[str]]:
    """(chunks, their searched texts), read once."""
    from eval_retrieval import CHUNKS, full_text, read_jsonl

    chunks = read_jsonl(CHUNKS)
    return chunks, [full_text(chunk) for chunk in chunks]


def searched(question: str, programme: str | None) -> list[str]:
    """The documents find_passages() looks at for this question."""
    return [stem for stem, doc in documents().items() if in_scope(question, doc, programme)]


def find_passages(question: str, programme: str | None) -> list[dict]:
    """The chunks for the prompt. Without a programme, the question decides which documents are searched."""
    # imported here so that recorded answers can be shown without numpy and torch
    import numpy as np

    import bge_m3
    from eval_retrieval import reranked
    from export_prompts import PASSAGES, with_links

    chunks, texts = load_chunks()
    dense, _ = bge_m3.scores([question], texts)
    allowed = np.array([[in_scope(question, chunk, programme) for chunk in chunks]])
    scores = reranked(np.where(allowed, dense, -np.inf), [question], texts)[0]
    return with_links([chunks[i] for i in np.argsort(-scores)[:PASSAGES]], {chunk["id"]: chunk for chunk in chunks})


def options(think: bool) -> dict:
    """The settings of the evaluation. The last two switch thinking, one for Ollama and one for llama-server."""
    return {"temperature": 0, "seed": 0, "max_tokens": THINKING_TOKENS if think else ANSWER_TOKENS,
            "reasoning_effort": "medium" if think else "none", "chat_template_kwargs": {"enable_thinking": think}}


def ask_model(messages: list[dict], think: bool = False) -> str:
    """Send the prompt to the language model and return its answer, without its thoughts."""
    body = json.dumps({"model": LLM_MODEL, "messages": messages, **options(think)}).encode()
    request = urllib.request.Request(LLM_URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=600) as reply:
            choice = json.load(reply)["choices"][0]
            answer = (choice["message"]["content"] or "").strip()
            is_cut_off = choice.get("finish_reason") == "length"
    except urllib.error.HTTPError as error:  # for example 404: Ollama does not have the model
        raise ModelError(f"The language model server refused the request (status {error.code}).") from error
    except (OSError, http.client.HTTPException) as error:  # not reachable, timeout or cut off
        raise ModelError("The language model is not reachable. Start it, then ask again.") from error
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        raise ModelError("The language model sent a reply that cannot be read. Ask again.") from error
    if think and is_cut_off:  # the thoughts used up the tokens, so conditions may be missing at the end
        raise ModelError("The language model thought for too long. Choose a quick answer or rephrase the question.")
    if not answer:
        raise ModelError("The language model sent an empty answer. Ask again or rephrase the question.")
    return answer


def answer(question: str, programme: str | None = None, think: bool = False) -> dict:
    """Search, ask the model and return what the page shows. Thinking first takes longer."""
    from export_prompts import SYSTEM, prompt_texts, user_message

    passages = find_passages(question, programme)
    texts = prompt_texts(passages)
    reply = ask_model([{"role": "system", "content": SYSTEM},
                       {"role": "user", "content": user_message(question, texts)}], think)
    return {**result(reply, [(chunk["id"], text) for chunk, text in zip(passages, texts)]),
            "searched": searched(question, programme)}
