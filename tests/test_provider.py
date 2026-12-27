import pytest
import requests
from agents import gemini


@pytest.mark.parametrize("key", ["", "test"])
def test_local_text_and_vision_without_grounding(monkeypatch, key):
    calls = []

    def limit(*args, **kwargs):
        response = requests.Response()
        response.status_code = 429
        response._content = b"{}"
        return response

    def local(session, url, **kwargs):
        assert not session.trust_env
        assert url == "http://127.0.0.1:11434/api/generate"
        assert not kwargs["allow_redirects"]
        assert "headers" not in kwargs
        calls.append(kwargs["json"])
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"response":"hello"}'
        return response

    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setattr(requests, "post", limit)
    monkeypatch.setattr(requests.Session, "post", local)
    assert gemini.generate("ask")["model_provider"] == "Ollama"
    assert (
        gemini.generate("read", image={"data": "aGVsbG8=", "mimeType": "image/png"})[
            "answer"
        ]
        == "hello"
    )
    with pytest.raises(gemini.ProviderError):
        gemini.generate("search", web=True)
    assert calls == [
        {"model": "test-model", "prompt": "ask", "stream": False},
        {
            "model": "test-model",
            "prompt": "read",
            "stream": False,
            "images": ["aGVsbG8="],
        },
    ]


def test_broken_local_model_fails_cleanly(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "absent")
    monkeypatch.delenv("GEMINI_API_KEY")

    def fail(*args, **kwargs):
        raise requests.ConnectionError("secret details")

    monkeypatch.setattr(requests.Session, "post", fail)
    with pytest.raises(gemini.ProviderError, match="Ollama") as error:
        gemini.generate("hello")
    assert "secret details" not in str(error.value)
