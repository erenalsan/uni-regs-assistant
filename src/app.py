"""Serve the web page of the assistant. Needs nothing beyond what assistant.py needs.

Usage (from the project root):
    python src/app.py               answers new questions; needs data/processed/chunks.jsonl and a language model
    python src/app.py --recorded    shows recorded answers of the evaluation; needs only Python
Then open http://127.0.0.1:8000
"""

import json
import re
import sys
import threading
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import assistant
from programme import LEVELS

PAGE = Path(__file__).resolve().parent / "page"
EVAL = assistant.ROOT / "eval"
PORT = 8000
MAX_QUESTION = 500  # characters
EXAMPLES = ["Wie lange darf die Masterarbeit dauern?", "Can my written work be checked with plagiarism software?",
            "Wann muss ich den Antrag auf Nachteilsausgleich stellen?",
            "How long can a written exam last in the bachelor?"]


class BadRequest(Exception):
    """The request cannot be answered; the message is shown to the user."""


def read_records(path: Path) -> dict[str, dict]:
    """Question id -> row, only the rows with the prompts the assistant uses ("q001@six")."""
    rows = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {row["id"].removesuffix("@six"): row for row in rows if row["id"].endswith("@six")}


def recorded_answers() -> dict[str, dict]:
    """Question -> reply for the dev questions, as answered by Gemma 4 26B in the evaluation."""
    prompts = read_records(EVAL / "variants" / "colab_308.jsonl")
    replies = {}
    for key, row in read_records(EVAL / "variants" / "answers_308_26b.jsonl").items():
        content = prompts[key]["messages"][1]["content"]
        passages, _, question = content.removeprefix("Passages:\n\n").rpartition("\n\nQuestion: ")
        texts = [re.sub(r"^\[P\d+\] ", "", text) for text in re.split(r"\n\n(?=\[P\d+\] )", passages)]
        question = question.rpartition("\nAnswer in ")[0]
        reply = assistant.result(row["answer"], list(zip(prompts[key]["passages"], texts, strict=True)))
        # the evaluation left the choice of the documents to the question
        replies[question] = {**reply, "searched": assistant.searched(question, None)}
    return replies


def suggestions(recorded: dict[str, dict] | None) -> list[dict]:
    """The questions the page suggests, with their programme if it is known."""
    if recorded is None:
        return [{"question": question, "programme": None} for question in EXAMPLES]
    rows = map(json.loads, (EVAL / "questions_draft.jsonl").read_text(encoding="utf-8").splitlines())
    return [{"question": row["question"], "programme": row["programme"]} for row in rows if row["question"] in recorded]


def parse(body: bytes) -> tuple[str, str | None, bool]:
    """(question, programme, whether the model thinks first) of a request, checked."""
    try:
        data = json.loads(body)
        question, programme, think = data["question"].strip(), data.get("programme") or None, data.get("think", False)
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        raise BadRequest("The request cannot be read.") from error
    if not question:
        raise BadRequest("Write a question first.")
    if len(question) > MAX_QUESTION:
        raise BadRequest(f"Shorten the question to {MAX_QUESTION} characters.")
    if programme is not None and programme not in list(LEVELS):
        raise BadRequest("Choose a programme from the list.")
    if not isinstance(think, bool):
        raise BadRequest("The request cannot be read.")
    return question, programme, think


class Handler(SimpleHTTPRequestHandler):
    """The files of the page, GET /info and POST /ask."""

    # Windows may name another type for .js, and browsers then refuse to run it
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".woff2": "font/woff2"}
    one_at_a_time = threading.Lock()  # one GPU, and the caches of the search are files

    def __init__(self, *args, recorded: dict[str, dict] | None = None, **kwargs):
        self.recorded = recorded
        super().__init__(*args, directory=str(PAGE), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", "default-src 'self'")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def reply(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/info":
            return super().do_GET()
        self.reply(200, {"examples": EXAMPLES, "programmes": LEVELS, "documents": assistant.shelf(),
                         "suggestions": suggestions(self.recorded), "recorded": self.recorded is not None})

    def do_POST(self) -> None:
        if self.path != "/ask":
            return self.reply(404, {"error": "Unknown address."})
        try:
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or int(length) > 10_000:
                raise BadRequest("The request is empty or too long.")
            self.reply(200, self.answer(*parse(self.rfile.read(int(length)))))
        except BadRequest as error:
            self.reply(400, {"error": str(error)})
        except assistant.ModelError as error:
            self.reply(502, {"error": str(error)})
        except Exception:  # the page needs a reply in any case; the details belong in the log
            self.log_error("%s", traceback.format_exc())
            self.reply(500, {"error": "Something failed while searching. The server log shows the cause."})

    def answer(self, question: str, programme: str | None, think: bool) -> dict:
        if self.recorded is None:
            with self.one_at_a_time:
                return assistant.answer(question, programme, think)
        if question not in self.recorded:
            raise BadRequest("This preview only has recorded answers. Choose one of the suggested questions.")
        return self.recorded[question]


def main() -> None:
    recorded = recorded_answers() if "--recorded" in sys.argv else None
    if recorded is None:
        assistant.load_chunks()  # fail now, not at the first question
    server = ThreadingHTTPServer(("127.0.0.1", PORT), partial(Handler, recorded=recorded))
    print(f"http://127.0.0.1:{PORT}" + (f" ({len(recorded)} recorded answers)" if recorded else ""), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
