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
from common import QUESTIONS, VARIANTS, read_jsonl
from programme import LEVELS

PAGE = Path(__file__).resolve().parent / "page"
PORT = 8000
MAX_QUESTION = 500  # characters
EXAMPLES = ["Wie lange darf die Masterarbeit dauern?", "Can my written work be checked with plagiarism software?",
            "Wann muss ich den Antrag auf Nachteilsausgleich stellen?",
            "How long can a written exam last in the bachelor?"]


class BadRequest(Exception):
    """The request cannot be answered; the message is shown to the user."""


def read_records(path: Path) -> dict[str, dict]:
    """Question id -> row, only the rows with the prompts the assistant uses ("q001@six")."""
    return {row["id"].removesuffix("@six"): row for row in read_jsonl(path) if row["id"].endswith("@six")}


def recorded_answers() -> dict[str, dict]:
    """Question -> reply for the dev questions, as answered by Gemma 4 26B in the evaluation."""
    prompts = read_records(VARIANTS / "colab_308.jsonl")
    replies = {}
    for key, row in read_records(VARIANTS / "answers_308_26b.jsonl").items():
        content = prompts[key]["messages"][1]["content"]
        passages, _, question = content.removeprefix("Passages:\n\n").rpartition("\n\nQuestion: ")
        texts = [re.sub(r"^\[P\d+\] ", "", text) for text in re.split(r"\n\n(?=\[P\d+\] )", passages)]
        question = question.rpartition("\nAnswer in ")[0]
        reply = assistant.result(row["answer"], list(zip(prompts[key]["passages"], texts, strict=True)))
        # the evaluation left the choice of the documents to the question
        replies[question] = {**reply, "searched": assistant.searched(question, None)}
    return replies


def suggestions() -> list[dict]:
    """The questions the page suggests, with their programme if it is known. The test questions stay unseen."""
    if not QUESTIONS.exists():  # eval/ was not copied to the other computer
        return [{"question": question, "programme": None} for question in EXAMPLES]
    return [{"question": row["question"], "programme": row["programme"]}
            for row in read_jsonl(QUESTIONS) if row["split"] == "dev"]


def parse(body: bytes) -> tuple[str, str | None, str]:
    """(question, programme, id) of a request, checked. The id is chosen by the page, to ask for the draft."""
    try:
        data = json.loads(body)
        question, programme = data["question"].strip(), data.get("programme") or None
        request_id = str(data.get("id") or "")[:40]
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        raise BadRequest("The request cannot be read.") from error
    if not question:
        raise BadRequest("Write a question first.")
    if len(question) > MAX_QUESTION:
        raise BadRequest(f"Shorten the question to {MAX_QUESTION} characters.")
    if programme is not None and programme not in list(LEVELS):
        raise BadRequest("Choose a programme from the list.")
    return question, programme, request_id


class Handler(SimpleHTTPRequestHandler):
    """The files of the page, GET /info, POST /ask and, while that is running, GET /draft?<id>."""

    # Windows may name another type for .js, and browsers then refuse to run it
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".woff2": "font/woff2"}
    one_at_a_time = threading.Lock()  # one GPU, and the caches of the search are files
    drafts: dict[str, dict] = {}  # id of a running request -> its unfinished answer

    def __init__(self, *args, recorded: dict[str, dict] | None = None, **kwargs):
        self.recorded = recorded
        super().__init__(*args, directory=str(PAGE), **kwargs)

    def end_headers(self) -> None:
        """Every reply forbids content from other servers and is asked for again after a change."""
        self.send_header("Content-Security-Policy", "default-src 'self'")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_request(self, code="-", size="-") -> None:
        """One line per request, except for the drafts."""
        if not getattr(self, "path", "").startswith("/draft"):  # asked for several times per second; no path if broken
            super().log_request(code, size)

    def reply(self, status: int, data: dict) -> None:
        """Send the data as JSON."""
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """The draft of a running answer, what the page needs to start, or a file of the page."""
        path, _, query = self.path.partition("?")
        if path == "/draft":
            self.reply(200, self.drafts.get(query, {}))
        elif path == "/info":
            self.reply(200, {"examples": EXAMPLES, "programmes": LEVELS, "documents": assistant.shelf(),
                             "suggestions": suggestions(), "recorded": self.recorded is not None})
        else:
            super().do_GET()

    def do_POST(self) -> None:
        """Answer a question. Every error gets a status and a sentence the page can show."""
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

    def answer(self, question: str, programme: str | None, request_id: str) -> dict:
        """The recorded answer, or a new one whose draft can be read while it is written."""
        if self.recorded is None:
            on_draft = partial(self.drafts.__setitem__, request_id) if request_id else None
            try:
                with self.one_at_a_time:
                    return assistant.answer(question, programme, on_draft)
            finally:
                self.drafts.pop(request_id, None)
        if question not in self.recorded:
            raise BadRequest("This preview only has recorded answers. Choose one of the suggested questions.")
        return self.recorded[question]


class Server(ThreadingHTTPServer):
    """One thread per request, so the page and the drafts answer while the model writes."""

    request_queue_size = 128  # the default of 5 refuses connections when a browser loads all files of the page at once


def warm_up() -> None:
    """Load the search models while the page is already open; a question waits until they are there."""
    with Handler.one_at_a_time:
        assistant.load_models()


def main() -> None:
    """Start the server, with recorded answers or with the models."""
    recorded = recorded_answers() if "--recorded" in sys.argv else None
    if recorded is None:
        assistant.load_chunks()  # fail now, not at the first question
        threading.Thread(target=warm_up, daemon=True).start()
    server = Server(("127.0.0.1", PORT), partial(Handler, recorded=recorded))
    print(f"http://127.0.0.1:{PORT}" + (f" ({len(recorded)} recorded answers)" if recorded else ""), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
