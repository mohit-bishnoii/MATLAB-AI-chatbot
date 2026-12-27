import pytest
import requests
from agents import mathworks, web_search
from agents.gemini import ProviderError


@pytest.mark.parametrize(
    ("query", "ending"),
    [
        (
            "How do I plot two y axes on a chart in MATLAB?",
            "plotting-with-two-y-axes.html",
        ),
        ("How do I choose a Simulink solver?", "choose-a-solver.html"),
        (
            "Why do I get incompatible array sizes?",
            "compatible-array-sizes-for-basic-operations.html",
        ),
        ("Index exceeds array bounds", "array-indexing.html"),
        (
            "Undefined function or variable",
            "resolve-error-undefined-function-or-variable.html",
        ),
        (
            "Simulink target firewall issue",
            "troubleshoot-communication-failure-through-firewall.html",
        ),
    ],
)
def test_topic_ranking(query, ending):
    assert not web_search.named_functions(query)
    assert mathworks.topics(query)[0].endswith(ending)


def test_no_key_or_quota_still_yields_sourced_topic(monkeypatch):
    calls = []

    def fetch(url, **kwargs):
        calls.append(url)
        assert kwargs["allow_redirects"] is False
        result = requests.Response()
        result.status_code = 200
        result._content = b"<section><h1>Array Indexing</h1><p>Use a row and column to access a matrix element.</p><pre>A(3,2)</pre></section>"
        return result

    def unavailable(prompt, **kw):
        assert not kw.get("web")
        raise ProviderError("Quota", 429)

    monkeypatch.setattr(requests, "get", fetch)
    monkeypatch.setattr(web_search, "generate", unavailable)
    monkeypatch.setattr(mathworks, "monotonic", lambda: 120)
    for key in ("test", ""):
        monkeypatch.setenv("GEMINI_API_KEY", key)
        result = web_search.search(
            "prior private history", "How does array indexing work?"
        )
        assert "A(3,2)" in result["answer"]
        assert result["source_provider"] == "MathWorks"
        assert result["contributing_links"] == calls
    assert calls == [
        "https://www.mathworks.com/help/matlab/learn_matlab/array-indexing.html"
    ]


def test_quota_cooldown_does_not_block_docs(monkeypatch):
    calls = []

    def busy(*args, **kwargs):
        calls.append(kwargs["web"])
        raise ProviderError("Quota", 429)

    monkeypatch.setattr(web_search, "generate", busy)
    for _ in range(2):
        with pytest.raises(ProviderError) as error:
            web_search.search("news", "What changed in MATLAB R2026b?")
        assert error.value.status == 429
    assert calls == [True]
    monkeypatch.setattr(web_search, "lookup", lambda q: {"answer": "Reference"})
    assert web_search.search("example", "readmatrix")["answer"] == "Reference"


def test_missing_doc_does_not_poison_cache(monkeypatch):
    first = requests.Response()
    first.status_code = 404
    second = requests.Response()
    second.status_code = 200
    second._content = b'<h1>readmatrix</h1><p itemprop="purpose">Read a matrix</p>'
    responses = iter([first, second])
    monkeypatch.setattr(requests, "get", lambda *args, **kw: next(responses))
    assert web_search.lookup("readmatrix") is None
    assert web_search.lookup("readmatrix")["source_provider"] == "MathWorks"


def test_reject_external_paths():
    for path in (
        "//evil.invalid/help.html",
        "../x.html",
        "https://evil.invalid/a.html",
    ):
        with pytest.raises(ValueError):
            mathworks.page(path)
