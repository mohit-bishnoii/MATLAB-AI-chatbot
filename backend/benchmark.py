"""Reproduce a mode switch offline and count calls without using any API quota.

Run with requirements-rag installed. Real bundled text, simulated missing vector
matches and model replies. Measures local processing only, never provider latency.
"""

import os
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from agents import answerRagAgent as rag
from main import run_qna_workflow


def measure(question):
    history = [
        {
            "mode": "Web Search",
            "question": "Tell me about One Piece",
            "answer": "One Piece manga",
        },
        {
            "mode": "Web Search",
            "question": "Which MATLAB release introduced readmatrix?",
            "answer": "R2019a",
        },
    ]
    searches, calls = [], []

    def search(q, k):
        searches.append(q)
        return [
            SimpleNamespace(
                page_content="Unrelated article", metadata={"source": "other"}
            )
        ]

    def reply(prompt, **kw):
        calls.append(prompt)
        if kw.get("schema"):
            return {"answer": '{"sources":[],"answer":"Model guidance"}'}
        if prompt.startswith("Return a JSON"):
            return {"answer": '["a","b","c","d"]'}
        return {"answer": "Model guidance"}

    store = SimpleNamespace(similarity_search=search, index_to_docstore_id={})
    started = perf_counter()
    with (
        patch.dict(
            os.environ,
            ENABLE_RAG="true",
            RAG_INDEX="bundled",
            RAG_EXPAND_QUERIES="false",
        ),
        patch.object(rag, "load_store", return_value=store),
        patch.object(rag, "generate", side_effect=reply),
    ):
        run_qna_workflow(question, history)
    print(
        question,
        {
            "seconds": round(perf_counter() - started, 3),
            "generation_calls": len(calls),
            "vector_queries": len(searches),
            "web_history_leaked_into_prompt": any(
                "One Piece" in s for s in calls + searches
            ),
        },
    )


if __name__ == "__main__":
    for q in (
        "How do I implement a Kalman filter in MATLAB?",
        "How can I fit a Weibull distribution in MATLAB?",
        "How do I troubleshoot a firewall blocking the Simulink Real-Time target computer connection?",
    ):
        measure(q)
