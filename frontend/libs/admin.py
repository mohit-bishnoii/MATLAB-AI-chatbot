import json

import pandas as pd
import streamlit as st

from libs.api import call
from libs.chat import show_answer


def admin():
    st.title("Admin Dashboard")
    users = call("/admin/users")["users"]
    logs = call("/admin/raw_logs")
    names = {u["user_id"]: u["username"] for u in users}
    sessions = {}
    rows = []
    for doc in logs:
        uid = doc["user_id"]
        for chat in doc.get("chat_history", []):
            messages = chat.get("messages", [])
            if not messages:
                continue
            cid = chat["chat_id"]
            sessions[cid] = messages
            rows.append(
                {
                    "username": names.get(uid, uid),
                    "chat_id": cid,
                    "chat_name": chat.get("chat_name", "Chat"),
                    "turns": len(messages),
                    "timestamp": messages[-1].get("timestamp"),
                }
            )
    a, b, c = st.columns(3)
    a.metric("Total Users", len(users))
    b.metric("Nonempty Chats", len(rows))
    c.metric("Chats/User", round(len(rows) / len(users), 2) if users else 0)
    st.download_button(
        "Download raw logs", json.dumps(logs), "logs.json", "application/json"
    )
    if not rows:
        st.info("No messages yet.")
        return
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(
        df.pop("timestamp"), utc=True, errors="coerce", format="mixed"
    ).dt.date
    dates = df.date.dropna()
    if not dates.empty:
        st.subheader("Chats by last activity")
        st.line_chart(df.groupby("date").size().rename("Chats"))
    st.subheader("Top users by chat count")
    st.bar_chart(df.username.value_counts().head(10))
    summary = (
        df.groupby("username")
        .agg(chats=("chat_id", "size"), last_activity=("date", "max"))
        .reset_index()
    )
    st.dataframe(summary)
    st.download_button(
        "Download CSV", summary.to_csv(index=False), "user_stats.csv", "text/csv"
    )
    st.subheader("Chat details")
    selected = st.selectbox(
        "User", [None, *names.values()], format_func=lambda x: x or "All users"
    )
    if selected:
        df = df[df.username == selected]
    if not dates.empty:
        period = st.date_input("Date range", [dates.min(), dates.max()])
        if len(period) == 2:
            df = df[df.date.between(*period)]
    keyword = st.text_input("Keyword in messages").casefold()
    if keyword:
        df = df[
            df.chat_id.map(
                lambda cid: (
                    keyword in json.dumps(sessions[cid], ensure_ascii=False).casefold()
                )
            )
        ]
    st.dataframe(df)
    if df.empty:
        st.info("No matching chats.")
        return
    labels = {
        r.chat_id: f"{r.username} · {r.chat_name} · {r.chat_id[:6]}"
        for r in df.itertuples()
    }
    cid = st.selectbox("Chat", list(labels), format_func=labels.get)
    for i, msg in enumerate(sessions[cid], 1):
        with st.expander(f"Turn {i} · {msg.get('timestamp', '')}"):
            st.write(msg.get("question", ""))
            show_answer(msg.get("answer", ""))
