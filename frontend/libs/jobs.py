"""Each session owns its futures. Workers never read mutable Streamlit state."""

from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from time import perf_counter

import streamlit as st

from libs.api import ApiError, logout, request_api

_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chat")


@dataclass(frozen=True)
class Pending:
    question: str
    future: Future
    started: float


def _answer(token, cid, mode, question, image):
    if image:
        question = request_api("/image-to-query", token, files={"file": image})["query"]
    request_api(
        "/ask", token, data={"chat_id": cid, "mode": mode, "question": question}
    )
    # Flask has committed the answer to its original chat before returning.
    return perf_counter()


def submit(jobs, cid, mode, question, image=None):
    if cid not in jobs:
        started = perf_counter()
        future = _pool.submit(
            _answer, st.session_state.token, cid, mode, question, image
        )
        jobs[cid] = Pending(question, future, started)
        # Avoid a polling cycle for immediate cache hits.
        wait([future], timeout=0.15)
    st.rerun()


def finish(jobs, cid):
    if cid not in jobs or not jobs[cid].future.done():
        return None
    job = jobs.pop(cid)
    try:
        elapsed = job.future.result() - job.started
        return f"Answered in {elapsed:.1f} seconds"
    except ApiError as exc:
        if exc.status == 401:
            logout()
            st.rerun()
        st.error(f"{job.question[:100]} — {exc}")
    except (KeyError, ValueError, TypeError, RuntimeError):
        st.error("The background request failed. Check the server and retry.")


@st.fragment(run_every=1)
def progress(job):
    if job.future.done():
        st.rerun()
    st.caption(
        f"Working for {perf_counter() - job.started:.0f} s. You can switch chats."
    )
