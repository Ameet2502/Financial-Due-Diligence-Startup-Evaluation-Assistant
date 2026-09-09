"""Streamlit entrypoint: a pure HTTP client over the FastAPI backend.

Page config, session state, and wiring of the upload/chat components -
no LangChain, Qdrant, or Ollama imports here by design (see
services/api_client.py).
"""

import logging

import streamlit as st
from components.chat_window import render_message_history
from components.sidebar import render_sidebar
from components.upload_panel import render_ingestion_status
from services.api_client import ApiClient

logging.basicConfig(
    level="INFO", format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Financial DD Assistant", page_icon="📊", layout="wide")
st.title("📊 Financial Due Diligence & Startup Evaluation Assistant")
st.caption(
    "Hybrid RAG over SEC filings, financial memos, and pitch decks — fully local via Ollama."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False

api_client = ApiClient()

render_sidebar(api_client)
render_ingestion_status()
render_message_history()

if prompt := st.chat_input("Ask about the ingested documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not st.session_state.documents_processed:
            answer = "Please upload and ingest at least one document first."
            st.warning(answer)
            sources = []
        else:
            with st.spinner("Retrieving context and generating an answer..."):
                try:
                    result = api_client.query(
                        prompt, top_k_reranked=st.session_state.get("top_k_reranked")
                    )
                    answer = result["answer"]
                    sources = result["sources"]
                    st.markdown(answer)
                    if sources:
                        with st.expander(f"Sources ({len(sources)})"):
                            for source in sources:
                                score = source.get("rerank_score")
                                score_str = f"{score:.3f}" if score is not None else "n/a"
                                st.markdown(
                                    f"**{source['source']}**, p.{source['page_number']} "
                                    f"(rerank score: {score_str})\n\n> {source['snippet']}"
                                )
                except Exception as exc:  # noqa: BLE001
                    logger.error("Query failed: %s", exc)
                    answer = f"Something went wrong while answering: {exc}"
                    st.error(answer)
                    sources = []

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
