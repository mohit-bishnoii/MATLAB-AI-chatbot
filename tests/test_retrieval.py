import pytest
from agents import answerRagAgent as rag
from agents.gemini import ProviderError


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('["One","Two","One"]', ["One", "Two"]),
        ('```json\n["Three"]\n```', ["Three"]),
        ("bad output", ["original"]),
        ('[null,1,""]', ["original"]),
    ],
)
def test_search_query_formats(monkeypatch, raw, expected):
    monkeypatch.setattr(rag, "generate", lambda _: {"answer": raw})
    assert rag.generate_search_queries("original") == expected


def test_corrupt_index(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_RAG", "true")
    monkeypatch.setenv("RAG_INDEX", "bundled")
    monkeypatch.setattr(rag, "ROOT", tmp_path)
    (tmp_path / "faiss_vector_store").mkdir()
    (tmp_path / "faiss_vector_store/index.faiss").write_bytes(b"wrong")
    rag.load_store.cache_clear()
    with pytest.raises(ProviderError):
        rag.AnswerRagAgent("test")


def test_faiss(monkeypatch, tmp_path, model):
    pytest.importorskip("faiss")
    pytest.importorskip("langchain_community")
    from langchain_community.vectorstores import FAISS
    from langchain_core.embeddings import Embeddings

    class Tiny(Embeddings):
        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

        def embed_query(self, text):
            return [float("plot" in text), 1.0]

    store = FAISS.from_texts(
        ["plot data", "index data"],
        Tiny(),
        metadatas=[
            {"source": "https://example.org/plot"},
            {"source": "https://example.org/index"},
        ],
    )
    store.save_local(str(tmp_path))
    store = FAISS.load_local(
        str(tmp_path), Tiny(), allow_dangerous_deserialization=True
    )
    monkeypatch.setenv("ENABLE_RAG", "true")
    monkeypatch.setenv("RAG_SEARCH", "vector")
    monkeypatch.setattr(rag, "load_store", lambda: store)
    result = rag.AnswerRagAgent("plot", k=1)
    assert result["contributing_links"] == ["https://example.org/plot"]
    assert "plot data" in str(model[-1])


def test_duplicate_hits_cannot_outvote_cross_query_matches():
    from langchain_core.documents import Document

    repeat = Document(page_content="repeated")
    consensus = Document(page_content="shared")
    assert rag.reciprocal_rank_fusion([[repeat] * 5 + [consensus], [consensus]]) == [
        consensus,
        repeat,
    ]


def test_remedy_is_retrieved_only_from_matching_article():
    from types import SimpleNamespace

    from langchain_core.documents import Document

    hit = Document(page_content="Connection failed", metadata={"source": "A"})
    fix = Document(
        page_content="### Try These Workarounds  \nRepair the connection",
        metadata={"source": "A"},
    )
    unrelated = Document(
        page_content="### Solution\nOther instructions", metadata={"source": "B"}
    )
    entries = [hit, fix, unrelated]
    store = SimpleNamespace(
        index_to_docstore_id=dict(enumerate(range(3))),
        docstore=SimpleNamespace(search=entries.__getitem__),
    )
    assert list(rag.include_remedies(store, [hit])) == [hit, fix]


def test_direct_article_uses_one_request_and_includes_remedy(model, monkeypatch):
    pytest.importorskip("langchain_community")
    from main import run_qna_workflow

    monkeypatch.setenv("ENABLE_RAG", "true")
    monkeypatch.setenv("RAG_INDEX", "bundled")
    monkeypatch.delenv("RAG_EXPAND_QUERIES", raising=False)
    monkeypatch.setattr(rag, "load_store", lambda: pytest.fail("Unnecessary BGE load"))
    question = "How do I troubleshoot a firewall blocking the Simulink Real-Time target computer connection?"
    answer = run_qna_workflow(question)
    assert len(model) == 1
    prompt = model[0]["contents"][0]["parts"][0]["text"]
    assert prompt.count("Resolve this issue by allowing MATLAB") == 1
    assert question in prompt
    assert len(answer["contributing_links"]) == 1
    assert answer["contributing_links"][0].endswith("through-firewall.html")
    assert not rag.match_article("Simulink Real-Time target", 6)


def test_local_index_uses_one_search_unless_expansion_requested(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def search(q, k):
        calls.append(q)
        return []

    store = SimpleNamespace(similarity_search=search, index_to_docstore_id={})
    monkeypatch.setenv("RAG_INDEX", "local")
    monkeypatch.setattr(rag, "load_store", lambda: store)
    monkeypatch.setattr(rag, "generate_search_queries", lambda q: ["more", "more"])
    monkeypatch.delenv("RAG_EXPAND_QUERIES", raising=False)
    rag.retrieve("original", "original", 6)
    assert calls == ["original"]
    rag.retrieve("original", "original", 6, expand=True)
    assert calls == ["original", "original", "more"]


def test_article_cache_verifies_bytes_before_loading(tmp_path):
    path = tmp_path / "index.pkl"
    path.write_bytes(b"untrusted")
    with pytest.raises(ValueError, match="Unexpected bundled index"):
        rag.articles(path)


@pytest.mark.parametrize("ids", [[2], [], [9], [True]])
def test_one_call_cites_only_valid_evidence(monkeypatch, ids):
    import json

    from langchain_core.documents import Document

    docs = [
        Document(page_content=url, metadata={"source": url})
        for url in ("wrong", "right")
    ]
    calls = []

    def reply(*args, **kwargs):
        calls.append(args)
        return {"answer": json.dumps({"sources": ids, "answer": "Solution"})}

    monkeypatch.setattr(rag, "generate", reply)
    result = rag.grounded_answer("MATLAB issue", docs)
    assert result["answer"] == "Solution" and len(calls) == 1
    assert result["contributing_links"] == (["right"] if ids == [2] else [])
    assert ("notice" in result) == (ids != [2])


@pytest.mark.parametrize(
    "question",
    [
        "How do I implement a Kalman filter in MATLAB?",
        "Fit a Weibull distribution in MATLAB",
    ],
)
def test_mode_change_is_one_generation_without_vectors(monkeypatch, model, question):
    pytest.importorskip("langchain_community")
    from main import run_qna_workflow

    monkeypatch.setenv("ENABLE_RAG", "true")
    monkeypatch.setattr(
        rag, "load_store", lambda: pytest.fail("unexpected model startup")
    )
    result = run_qna_workflow(
        question, [{"mode": "Web Search", "question": "One Piece"}]
    )
    assert len(model) == 1 and "One Piece" not in str(model)
    if "Kalman" in question:
        assert result["contributing_links"][0].endswith("kalman-filtering.html")
    else:
        assert "notice" in result


def test_quota_on_direct_match_preserves_excerpt_not_sticky(monkeypatch):
    pytest.importorskip("langchain_community")
    from main import run_qna_workflow

    question = "How do I troubleshoot a Simulink firewall connection problem?"
    monkeypatch.setenv("ENABLE_RAG", "true")

    def busy(*args, **kwargs):
        raise ProviderError("busy", 429)

    monkeypatch.setattr(rag, "generate", busy)
    answer = run_qna_workflow(question)
    assert "allowing MATLAB" in answer["answer"]
    assert answer["excerpt_only"] and answer["contributing_links"]
    monkeypatch.setattr(
        rag, "generate", lambda q, **kw: {"answer": '{"sources":[2],"answer":"Fixed!"}'}
    )
    history = [
        {"question": question, "mode": "MATLAB Troubleshooting", "answer": answer}
    ]
    assert run_qna_workflow(question, history)["answer"] == "Fixed!"


def test_passage_coverage_and_identifier_ranking():
    pytest.importorskip("langchain_community")
    # A train simulation and neural-network code generation both partially match.
    assert not rag.search_passages("How do I train a neural network in MATLAB?", 6)
    docs = rag.search_passages("Cannot connect to target TargetPC1", 6)
    assert "TargetPC1" in docs[0].page_content
    assert all("through-firewall" in doc.metadata["source"] for doc in docs)
