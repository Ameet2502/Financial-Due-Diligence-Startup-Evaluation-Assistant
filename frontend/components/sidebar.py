"""Sidebar: document upload UI + backend health indicator."""

import logging

import streamlit as st
from services.api_client import ApiClient

logger = logging.getLogger(__name__)


def render_sidebar(api_client: ApiClient) -> None:
    with st.sidebar:
        st.header("Configuration")

        health = api_client.health()
        if health.get("status") == "ok":
            st.success("Backend, Qdrant, and Ollama are all reachable.")
        elif health.get("status") == "degraded":
            qdrant_ok = health.get("qdrant_reachable")
            ollama_ok = health.get("ollama_reachable")
            st.warning(
                f"Backend reachable, but degraded (Qdrant: {qdrant_ok}, Ollama: {ollama_ok})."
            )
        else:
            st.error("Cannot reach the backend API. Is the `backend` service running?")

        st.divider()
        st.subheader("Upload financial documents")
        uploaded_files = st.file_uploader(
            "SEC filings, memos, pitch decks (PDF)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.get('uploader_counter', 0)}",
        )

        if uploaded_files and st.button("Ingest documents", type="primary"):
            with st.spinner(f"Ingesting {len(uploaded_files)} file(s)..."):
                try:
                    files_payload = [(f.name, f.getvalue()) for f in uploaded_files]
                    result = api_client.ingest(files_payload)
                    st.session_state.documents_processed = True
                    for summary in result["files"]:
                        if summary["errors"]:
                            st.error(f"{summary['filename']}: {'; '.join(summary['errors'])}")
                        else:
                            st.success(
                                f"{summary['filename']}: {summary['num_child_chunks']} chunks "
                                f"({summary['num_tables_detected']} tables) indexed."
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.error("Ingestion request failed: %s", exc)
                    st.error(f"Ingestion failed: {exc}")

        st.divider()
        st.session_state.top_k_reranked = st.slider(
            "Chunks used per answer (post-rerank)", min_value=1, max_value=10, value=5
        )

        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()
