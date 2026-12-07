"""
Streamlit frontend (CLAUDE.md §12, stage 7). Start the API first, then:

    uvicorn app.api.main:app --port 8000
    streamlit run frontend/streamlit_app.py

Three pages: analyse one denial, batch triage, about. Every analysis is done
by the API; the frontend only collects inputs and shows results.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Streamlit puts this file's folder on sys.path; the repo root must come first so `app` is the
# backend package (this file is not called app.py for the same reason).
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from frontend import about_page, batch_page, claim_page  # noqa: E402

st.set_page_config(page_title="Claim denial analysis", page_icon="🩺", layout="wide")

analyze = st.Page(claim_page.render, title="Analyze a denial", icon="🔎", url_path="analyze", default=True)
batch = st.Page(batch_page.render, title="Batch triage", icon="📊", url_path="batch")
about = st.Page(about_page.render, title="About", icon="ℹ️", url_path="about")
st.session_state["_analyze_page"] = analyze    # the batch page opens a claim here
st.navigation([analyze, batch, about]).run()
