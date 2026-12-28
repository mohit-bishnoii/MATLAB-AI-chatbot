import os

import requests
import streamlit as st


def logout():
    st.session_state.clear()
    st.query_params.clear()


class ApiError(Exception):
    def __init__(self, message, status=0):
        super().__init__(message)
        self.status = status


def request_api(path, token, *, data=None, files=None, params=None):
    url = os.getenv("BACKEND_URL", "http://127.0.0.1:5000").rstrip("/") + path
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
    except requests.RequestException as exc:
        raise ApiError(
            "Cannot reach the chatbot API. Check BACKEND_URL and the Flask server."
        ) from exc
    if not res.ok:
        raise ApiError(
            body.get("error") or body.get("message") or "Request failed.",
            res.status_code,
        )
    return body


def call(path, **kwargs):
    try:
        return request_api(path, st.session_state.get("token"), **kwargs)
    except ApiError as exc:
        if exc.status == 401 and st.session_state.get("token"):
            logout()
            st.rerun()
        st.error(str(exc))
        st.stop()
