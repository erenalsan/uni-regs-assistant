"""Tests without the models: a fake language model and fixed passages. Usage: python src/test_app.py"""

import json
import socket
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import BaseHTTPRequestHandler

import app
import assistant

RULE = "Allgemeine Studien- und Prüfungsordnung (AStuPO) master – § 5 Dauer\n[1] Vier Semester.\nAbs. 3: Zitat …"


class FakeModel(BaseHTTPRequestHandler):
    """Answers like the OpenAI chat interface with whatever stands in reply."""

    reply: bytes = b""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.reply)

    def log_message(self, *args) -> None:
        pass


def serve(handler) -> str:
    """Start a server on a free port and return its address."""
    server = app.Server(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def post(address: str, data) -> tuple[int, dict]:
    """(status, reply) of a question to the page's server."""
    try:
        with urllib.request.urlopen(f"{address}/ask", json.dumps(data).encode()) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def fails(function, *args) -> bool:
    """Whether the call ends with an error that is meant for the user."""
    try:
        function(*args)
    except (app.BadRequest, assistant.ModelError):
        return True
    return False


def test_labels() -> None:
    """Two passages never have the same label."""
    ids = ["AStuPO_MSc_FIM#§ 5", "AStuPO_Bachelor_FIM#§ 5", "AStuPO_MSc_FIM#§ 9 [1/2]", "AStuPO_MSc_FIM#§ 9 [2/2]",
           "AStuPO_MSc_FIM#§ 7"]
    views = assistant.result("Ja [P1].", [(i, RULE) for i in ids])["passages"]
    assert [v["label"] for v in views] == ["§ 5 AStuPO Master", "§ 5 AStuPO Bachelor", "§ 9 AStuPO Master, part 1",
                                           "§ 9 AStuPO Master, part 2", "§ 7 AStuPO"]
    assert views[0]["title"] == "Dauer"
    assert (views[0]["lines"], views[0]["quotes"]) == (["[1] Vier Semester."], ["Abs. 3: Zitat …"])


def test_shelf() -> None:
    """Every document stands on the shelf once, amendments next to their regulation."""
    entries = assistant.shelf()
    assert sorted(e["id"] for e in entries) == sorted(assistant.documents())
    assert [e["group"] for e in entries] == sorted(e["group"] for e in entries)


def test_refusal() -> None:
    """The marker of a refusal is not shown; other answers stay as they are."""
    reply = assistant.result("NOT_COVERED. The rules do not say.", [])
    assert (reply["covered"], reply["answer"]) == (False, "The rules do not say.")
    assert assistant.result("**Ja** [P1].", [])["answer"] == "**Ja** [P1]."


def test_model_replies() -> None:
    """Every reply that cannot be used becomes an error for the user."""
    assistant.LLM_URL = serve(FakeModel)
    FakeModel.reply = json.dumps({"choices": [{"message": {"content": " Ja [P1]. "}}]}).encode()
    assert assistant.ask_model([]) == assistant.ask_model([], think=True) == "Ja [P1]."
    FakeModel.reply = json.dumps({"choices": [{"message": {"content": "Ja, a"}, "finish_reason": "length"}]}).encode()
    assert assistant.ask_model([]) == "Ja, a" and fails(assistant.ask_model, [], True)
    for FakeModel.reply in (b"<html>", b"{}", b'{"choices": [{"message": {"content": ""}}]}'):
        assert fails(assistant.ask_model, [])
    assistant.LLM_URL = "http://127.0.0.1:9"  # nobody listens there
    assert fails(assistant.ask_model, [])


def test_stream() -> None:
    """The answer grows piece by piece; a refusal is not shown early and a cut off stream is an error."""
    assistant.LLM_URL = serve(FakeModel)
    pieces = [{"delta": {"content": text}} for text in ("Ja", " [P1", "].")]
    lines = [{"choices": [piece]} for piece in (*pieces, {"delta": {}, "finish_reason": "stop"})] + [{"choices": []}]
    stream = [f"data: {json.dumps(line)}\n\n".encode() for line in lines]
    FakeModel.reply = b"".join(stream) + b"data: [DONE]\n\n"
    seen = []
    assert assistant.ask_model([], on_text=seen.append) == "Ja [P1]."
    assert seen[:3] == ["Ja", "Ja [P1", "Ja [P1]."]
    FakeModel.reply = b"".join(stream[:2])
    assert fails(assistant.ask_model, [], False, seen.append)
    assert all(map(assistant.may_refuse, ("", "**NOT", "NOT_COVERED. Die")))
    assert not any(map(assistant.may_refuse, ("No", "Ja")))


def test_passages_first() -> None:
    """The page gets the passages before the model writes, and no draft of a refusal."""
    originals, drafts = (assistant.find_passages, assistant.ask_model), []
    assistant.find_passages = lambda *_: [{"id": "AStuPO_MSc_FIM#§ 5", "doc": "x", "text": RULE, "context": ""}]
    try:
        for text in ("NOT_COVERED. No", "Ja"):
            assistant.ask_model = lambda _messages, on_text, text=text: on_text(text) or text
            assistant.answer("?", None, drafts.append)
    finally:
        assistant.find_passages, assistant.ask_model = originals
    assert [(draft["answer"], len(draft["passages"])) for draft in drafts] == [("", 1), ("", 1), ("Ja", 1)]


def test_draft() -> None:
    """The draft can be read while the answer is written and is gone afterwards."""
    address, during = serve(partial(app.Handler, recorded=None)), []

    def draft() -> dict:
        return json.load(urllib.request.urlopen(f"{address}/draft?7"))

    def answer(_question, _programme, on_draft):
        on_draft({"answer": "Ja"})
        during.append(draft())
        return {"answer": "Ja."}

    original, assistant.answer = assistant.answer, answer
    try:
        assert post(address, {"question": "?", "id": "7"}) == (200, {"answer": "Ja."})
    finally:
        assistant.answer = original
    assert (during, draft()) == ([{"answer": "Ja"}], {})


def test_broken_request() -> None:
    """A request that is not HTTP gets an error, not a closed connection."""
    host, port = serve(partial(app.Handler, recorded=None)).removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as connection:
        connection.sendall(b"GET /draft HTTP/x\r\n\r\n")
        assert b"400" in connection.recv(1000)


def test_server() -> None:
    """Good and bad requests in recorded mode."""
    recorded = app.recorded_answers()
    assert len(recorded) == 154
    address = serve(partial(app.Handler, recorded=recorded))
    question = next(iter(recorded))
    assert post(address, {"question": question})[1]["passages"]
    assert {entry["question"] for entry in app.suggestions()} == set(recorded)
    for reply in recorded.values():  # the page fades what was not searched, so no passage may come from there
        assert {view["doc"] for view in reply["passages"]} <= set(reply["searched"])
    for bad in ({"question": "?"}, {"question": " "}, {"question": "x" * 501}, {"programme": ""}, [],
                {"question": question, "programme": "B.Sc. Astrologie"}, {"question": question, "programme": ["x"]}):
        assert post(address, bad)[0] == 400, bad


def test_many_files() -> None:
    """A browser loads the files of the page at the same time; none may be refused."""
    address = serve(partial(app.Handler, recorded=None))
    with ThreadPoolExecutor(60) as pool:
        replies = pool.map(lambda _: urllib.request.urlopen(f"{address}/style.css").status, range(180))
        assert set(replies) == {200}


if __name__ == "__main__":
    app.Handler.log_message = lambda *_: None
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
