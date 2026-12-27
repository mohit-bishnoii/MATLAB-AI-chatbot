from datetime import datetime
from time import perf_counter

import streamlit as st

from libs.api import call


def show_answer(answer):
    if isinstance(answer, str):
        st.markdown(answer)
        return
    if answer.get("source_provider"):
        st.caption(f"Source: {answer['source_provider']}")
    if answer.get("notice"):
        st.info(answer["notice"])
    st.markdown(answer.get("answer", "No answer available."))
    links = dict.fromkeys(
        x
        for x in answer.get("contributing_links", [])
        if isinstance(x, str) and x.startswith(("https://", "http://"))
    )
    titles = answer.get("source_titles", [])
    for i, url in enumerate(list(links)[:5]):
        title = titles[i] if i < len(titles) else url
        st.link_button(f"{i + 1}. {title}", url)


def chat():
    uid = st.session_state.user_id
    chats = call(f"/user/chats/{uid}")["chats"]
    if not chats:
        chats = [call("/create-chat", data={})]
    names = {c["chat_id"]: c["chat_name"] for c in chats}
    with st.sidebar:
        st.title("🧠 Chats")
        if st.button("➕ New Chat"):
            created = call(
                "/create-chat",
                data={"chat_name": datetime.now().strftime("Chat %Y-%m-%d %H:%M:%S")},
            )
            st.session_state.selected = created["chat_id"]
            st.rerun()
        if st.session_state.get("selected") not in names:
            st.session_state.selected = next(iter(names))
        cid = st.radio(
            "Select a chat",
            list(names),
            key="selected",
            format_func=lambda i: f"{names[i]} · {i[:6]}",
        )
        if st.button("🗑️ Delete Chat"):
            call("/delete-chat", data={"chat_id": cid})
            st.rerun()
        mode = st.radio("Mode", ["MATLAB Troubleshooting", "Web Search"])
        with st.expander("Image troubleshooting"):
            image = st.file_uploader(
                "MATLAB screenshot", type=["jpg", "png", "jpeg"], key="image" + cid
            )
            if image and st.button("Generate Answer from Image"):
                with st.spinner("Reading screenshot…", show_time=True):
                    question = call(
                        "/image-to-query",
                        files={"file": (image.name, image.getvalue())},
                    )["query"]
                with st.spinner("Preparing answer…", show_time=True):
                    call(
                        "/ask",
                        data={"chat_id": cid, "question": question, "mode": mode},
                    )
        with st.expander("Autocomplete"):
            prefix = st.text_input(
                "Start a MATLAB question", max_chars=500, key="prefix" + cid
            )
            if st.button("Suggest", disabled=not prefix.strip()):
                st.session_state["options" + cid] = call(
                    "/suggest", params={"q": prefix}
                )["suggestions"]
            for suggestion in st.session_state.get("options" + cid, []):
                if st.button(suggestion, key=cid + suggestion):
                    st.session_state["input" + cid] = suggestion
    st.title("MATLAB Troubleshooter")
    for turn in call(f"/user/chat/{uid}/{cid}")["messages"]:
        with st.chat_message("user"):
            st.markdown(turn.get("question", ""))
        with st.chat_message("assistant"):
            show_answer(turn.get("answer", ""))
    question = st.chat_input("Type your message...", key="input" + cid)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        label = "Searching the web…" if mode == "Web Search" else "Preparing answer…"
        started = perf_counter()
        with st.chat_message("assistant"), st.spinner(label, show_time=True):
            result = call(
                "/ask", data={"chat_id": cid, "question": question, "mode": mode}
            )
            show_answer(result["answer"])
            st.caption(f"Answered in {perf_counter() - started:.1f} seconds")
