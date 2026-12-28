from pathlib import Path
from threading import Thread

import database
import pytest
from streamlit.testing.v1 import AppTest
from werkzeug.serving import make_server


@pytest.fixture
def ui(monkeypatch):
    server = make_server("127.0.0.1", 0, database.app, threaded=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("BACKEND_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    try:
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "frontend/app.py"),
            default_timeout=15,
        )
        app.query_params["user_id"] = "admin"
        yield app.run()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def button(ui, label):
    next(b for b in ui.button if label in b.label).click().run()
    assert not ui.exception and not ui.error


def login(ui, mode, name):
    ui.radio[0].set_value(mode).run()
    ui.text_input[0].set_value(name)
    ui.text_input[1].set_value("localtest")
    button(ui, mode)


def test_chat(ui, model):
    login(ui, "Sign Up", "reader")
    ui.chat_input[0].set_value("Fix MATLAB indexing").run()
    assert not ui.exception and not ui.error
    assert ui.markdown[-1].value == "Use MyVar(1)"
    button(ui, "New Chat")
    assert len(ui.radio[0].options) == 2 and not ui.chat_message
    button(ui, "Delete Chat")
    assert len(ui.chat_message) == 2
    button(ui, "Logout")
    login(ui, "Login", "reader")
    assert len(ui.chat_message) == 2
    button(ui, "Logout")
    login(ui, "Admin", "root")
    assert ui.metric[1].value == "1"
    ui.text_input[0].set_value("absent").run()
    assert not ui.exception and ui.info


def test_empty_admin(ui):
    login(ui, "Admin", "root")
    assert ui.metric[0].value == "0"
    button(ui, "Logout")


def test_image_and_web_controls(ui, model):
    from io import BytesIO

    from PIL import Image

    login(ui, "Sign Up", "image-user")
    data = BytesIO()
    Image.new("RGB", (8, 8)).save(data, "JPEG")
    ui.file_uploader[0].set_value(("shot.jpg", data.getvalue(), "image/jpeg")).run()
    button(ui, "Generate Answer from Image")
    assert model[0]["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"
    assert len(ui.chat_message) == 2
    assert ui.markdown[-1].value == "Use MyVar(1)"
    ui.radio[1].set_value("Web Search").run()
    ui.chat_input[0].set_value("What changed in MATLAB R2026b?").run()
    assert not ui.error and not ui.exception
    assert model[-1]["tools"] == [{"google_search": {}}]
    assert len(ui.chat_message) == 4
    assert ui.get("link_button")[-1].url == "https://example.org"
    ui.run()
    assert len(ui.chat_message) == 4
    assert ui.get("link_button")[-1].url == "https://example.org"


def test_switch_from_matlab_to_general_web_during_quota_limit(ui, monkeypatch, model):
    import requests
    from agents import web_search

    login(ui, "Sign Up", "same-chat")
    ui.chat_input[0].set_value("How do I fix an issue with MATLAB?").run()
    assert not ui.error and len(ui.chat_message) == 2
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setattr(web_search, "_google_retry_at", float("inf"))

    def wiki(url, **kwargs):
        assert url == "https://en.wikipedia.org/w/api.php"
        assert kwargs["params"]["titles"] == "one piece|One Piece"
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"query":{"pages":[{"title":"One Piece","ns":0,"extract":"A manga series."}]}}'
        return response

    monkeypatch.setattr(requests, "get", wiki)
    ui.radio[1].set_value("Web Search").run()
    ui.chat_input[0].set_value("can u tell me about one piece").run()
    assert not ui.error and not ui.exception
    assert ui.markdown[-1].value == "A manga series."
    assert ui.get("link_button")[-1].url.endswith("/wiki/One_Piece")
    ui.run()
    assert len(ui.chat_message) == 4 and len(model) == 1
    assert ui.markdown[-1].value == "A manga series."


def test_switch_during_request_keeps_answer_in_original_chat(ui, monkeypatch):
    from threading import Event

    started, release = Event(), Event()
    calls = []

    def slow(question, *args):
        calls.append(question)
        started.set()
        assert release.wait(15)
        return {"answer": "Saved in original chat", "contributing_links": []}

    monkeypatch.setattr(database, "run_qna_workflow", slow)
    login(ui, "Sign Up", "background")
    try:
        ui.chat_input[0].set_value("A slow MATLAB question").run()
        assert started.wait(2) and ui.chat_input[0].disabled
        job = next(iter(ui.session_state["pending"].values()))
        button(ui, "New Chat")
        assert not ui.chat_message and not ui.chat_input[0].disabled
    finally:
        release.set()
    job.future.result(timeout=5)
    ui.run()
    assert not ui.chat_message
    ui.radio[0].set_value(next(iter(ui.session_state["pending"]))).run()
    assert ui.markdown[-1].value == "Saved in original chat"
    assert calls == ["A slow MATLAB question"]
