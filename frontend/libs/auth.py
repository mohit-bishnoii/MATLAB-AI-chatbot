import streamlit as st

from libs.api import call


def login():
    st.title("🔐 Login / Sign Up")
    mode = st.radio("Select mode", ["Login", "Sign Up", "Admin"], horizontal=True)
    with st.form("auth_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button(mode)
    if submitted:
        result = call(
            "/signup" if mode == "Sign Up" else "/auth",
            data={"username": username, "password": password, "admin": mode == "Admin"},
        )
        st.session_state.clear()
        for field in ("user_id", "token", "is_admin"):
            st.session_state[field] = result[field]
        st.rerun()
