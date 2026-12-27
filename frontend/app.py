import streamlit as st
from libs.api import logout
from libs.auth import login
from libs.chat import chat
from libs.admin import admin

st.set_page_config(page_title="MATLAB Troubleshooter", page_icon="🤖")
if "user_id" in st.query_params:
    del st.query_params["user_id"]
if not st.session_state.get("token"):
    login()
else:
    st.sidebar.button("🚪 Logout", on_click=logout)
    if st.session_state.is_admin:
        admin()
    else:
        chat()
