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
