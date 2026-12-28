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


def test_groq_text_vision_and_search_isolation(monkeypatch):
    from agents.web_search import search

    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "private-groq")
    calls = []

    def send(url, **kw):
        calls.append((url, kw))
        assert not kw["allow_redirects"]
        res = requests.Response()
        res.status_code = 200
        if "groq.com" in url:
            assert kw["headers"]["Authorization"] == "Bearer private-groq"
            res._content = b'{"choices":[{"message":{"content":"Solution"}}]}'
        else:
            assert url == "https://api.tavily.com/search"
            assert kw["headers"]["Authorization"] == "Bearer private-tavily"
            assert kw["json"]["query"] == "recent headlines"
            res._content = b'{"answer":"News","results":[{"url":"javascript:invalid"},{"url":"https://example.com"}]}'
        return res

    monkeypatch.setattr(requests, "post", send)
    assert (
        gemini.generate("JSON", schema={"type": "object"})["model_provider"] == "Groq"
    )
    assert calls[0][1]["json"]["response_format"] == {"type": "json_object"}
    assert (
        gemini.generate("read", image={"mimeType": "image/png", "data": "abc"})[
            "answer"
        ]
        == "Solution"
    )
    assert (
        calls[1][1]["json"]["messages"][0]["content"][1]["image_url"]["url"]
        == "data:image/png;base64,abc"
    )
    with pytest.raises(gemini.ProviderError, match="TAVILY"):
        search("secret history", "recent headlines")
    monkeypatch.setenv("TAVILY_API_KEY", "private-tavily")
    assert search("secret history", "recent headlines")["contributing_links"] == [
        "https://example.com"
    ]
    assert len(calls) == 3


def test_groq_limit_does_not_forward_to_gemini(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test")

    def busy(url, **kw):
        assert url.startswith("https://api.groq.com/")
        response = requests.Response()
        response.status_code = 429
        return response

    monkeypatch.setattr(requests, "post", busy)
    with pytest.raises(gemini.ProviderError, match="Groq") as error:
        gemini.generate("hello")
    assert error.value.status == 429
