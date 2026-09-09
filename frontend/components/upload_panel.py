"""Standalone ingestion-status panel.

Kept separate from `sidebar.py` (which triggers ingestion) so the main
page can show a persistent summary of what's currently indexed without
re-running the upload widget.
"""

import streamlit as st


def render_ingestion_status() -> None:
    if not st.session_state.get("documents_processed"):
        st.info(
            "Upload and ingest at least one document from the sidebar to start asking questions."
        )
