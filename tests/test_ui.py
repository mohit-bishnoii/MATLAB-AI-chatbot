from pathlib import Path
from threading import Thread

import database
import pytest
from streamlit.testing.v1 import AppTest
from werkzeug.serving import make_server


@pytest.fixture
def ui(monkeypatch):
    server = make_server("127.0.0.1", 0, database.app)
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
    ui.chat_input[0].set_value("Look up readmatrix on MathWorks").run()
    assert not ui.error and not ui.exception
    assert model[-1]["tools"] == [{"google_search": {}}]
    assert len(ui.chat_message) == 4
    assert ui.get("link_button")[-1].url == "https://example.org"
    ui.run()
    assert len(ui.chat_message) == 4
    assert ui.get("link_button")[-1].url == "https://example.org"
