import sys
from pathlib import Path

import mongomock
import pytest

ROOT = Path(__file__).resolve().parents[1]
for name in ("frontend", "backend"):
    sys.path.insert(0, str(ROOT / name))
import database


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    from agents import mathworks, web_search

    mathworks._download.cache_clear()
    monkeypatch.setattr(web_search, "_google_retry_at", 0)
    monkeypatch.setattr(
        "requests.get", lambda *a, **kw: pytest.fail("Unexpected HTTP lookup")
    )
    monkeypatch.setattr(database, "db", mongomock.MongoClient().test)
    monkeypatch.setenv("ADMIN_USERNAME", "root")
    monkeypatch.setenv("ADMIN_PASSWORD", "localtest")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    for name in (
        "AI_PROVIDER",
        "GROQ_API_KEY",
        "TAVILY_API_KEY",
        "GROQ_MODEL",
        "RAG_SEARCH",
        "ENABLE_RAG",
        "RAG_EXPAND_QUERIES",
        "RAG_INDEX",
        "OLLAMA_MODEL",
        "WIKIPEDIA_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "requests.post", lambda *a, **kw: pytest.fail("Unexpected upstream call")
    )


@pytest.fixture
def model(monkeypatch):
    calls = []

    def reply(url, **kwargs):
        calls.append(kwargs["json"])
        prompt = calls[-1]["contents"][0]["parts"][0]["text"]
        text = "yes" if prompt.startswith("Is the current") else "Use MyVar(1)"

        if prompt.startswith("Answer the current MATLAB question"):
            assert (
                calls[-1]["generationConfig"]["responseMimeType"] == "application/json"
            )
            text = '{"sources":[1],"answer":"Use MyVar(1)"}'

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": text}]},
                            "groundingMetadata": {
                                "groundingChunks": [
                                    {"web": {"uri": "https://example.org"}}
                                ]
                            },
                        }
                    ]
                }

        return Response()

    monkeypatch.setattr("requests.post", reply)
    return calls
