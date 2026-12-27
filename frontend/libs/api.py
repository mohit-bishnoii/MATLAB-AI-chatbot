import os

import requests
import streamlit as st


def logout():
    st.session_state.clear()
    st.query_params.clear()


def call(path, *, data=None, files=None, params=None):
    url = os.getenv("BACKEND_URL", "http://127.0.0.1:5000").rstrip("/") + path
    token = st.session_state.get("token")
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        res = requests.request(
            "POST" if data is not None or files else "GET",
            url,
            headers=headers,
            json=data,
            files=files,
            params=params,
            timeout=(5, 450 if path == "/ask" else 115),
        )
        body = res.json()
    except requests.RequestException:
        st.error(
            "Cannot reach the chatbot API. Check BACKEND_URL and the Flask server."
        )
        st.stop()
    if res.status_code == 401 and token:
        logout()
        st.rerun()
    if not res.ok:
        st.error(body.get("error") or body.get("message") or "Request failed.")
        st.stop()
    return body
