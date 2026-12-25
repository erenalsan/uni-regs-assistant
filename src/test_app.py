"""Tests without the models: a fake language model and fixed passages. Usage: python src/test_app.py"""

import json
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
    try:
        with urllib.request.urlopen(f"{address}/ask", json.dumps(data).encode()) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def fails(function, *args) -> bool:
    try:
        function(*args)
    except (app.BadRequest, assistant.ModelError):
        return True
    return False


def test_labels() -> None:
    """Two passages never have the same label."""
    ids = ["AStuPO_MSc_FIM#§ 5", "AStuPO_Bachelor_FIM#§ 5", "AStuPO_MSc_FIM#§ 9 [1/2]", "AStuPO_MSc_FIM#§ 9 [2/2]", "AStuPO_MSc_FIM#§ 7"]
    views = assistant.result("Ja [P1].", [(i, RULE) for i in ids])["passages"]
    assert [v["label"] for v in views] == ["§ 5 AStuPO Master", "§ 5 AStuPO Bachelor", "§ 9 AStuPO Master, part 1",
                                           "§ 9 AStuPO Master, part 2", "§ 7 AStuPO"]
    assert (views[0]["title"], views[0]["lines"], views[0]["quotes"]) == ("Dauer", ["[1] Vier Semester."], ["Abs. 3: Zitat …"])


def test_shelf() -> None:
    """Every document stands on the shelf once, amendments next to their regulation."""
    entries = assistant.shelf()
    assert sorted(e["id"] for e in entries) == sorted(assistant.documents())
    assert [e["group"] for e in entries] == sorted(e["group"] for e in entries)


def test_refusal() -> None:
    reply = assistant.result("NOT_COVERED. The rules do not say.", [])
    assert (reply["covered"], reply["answer"]) == (False, "The rules do not say.")
    assert assistant.result("**Ja** [P1].", [])["answer"] == "**Ja** [P1]."


def test_model_replies() -> None:
    assistant.LLM_URL = serve(FakeModel)
    FakeModel.reply = json.dumps({"choices": [{"message": {"content": " Ja [P1]. "}}]}).encode()
    assert assistant.ask_model([]) == assistant.ask_model([], think=True) == "Ja [P1]."
    FakeModel.reply = json.dumps({"choices": [{"message": {"content": "Ja, a"}, "finish_reason": "length"}]}).encode()
    assert assistant.ask_model([]) == "Ja, a" and fails(assistant.ask_model, [], True)
    for FakeModel.reply in (b"<html>", b"{}", b'{"choices": [{"message": {"content": ""}}]}'):
        assert fails(assistant.ask_model, [])
    assistant.LLM_URL = "http://127.0.0.1:9"  # nobody listens there
    assert fails(assistant.ask_model, [])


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
    app.Handler.log_message = lambda *args: None
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
