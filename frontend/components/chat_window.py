"""Chat message rendering, including source-citation display."""

import streamlit as st


def render_message_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander(f"Sources ({len(message['sources'])})"):
                    for source in message["sources"]:
                        score = source.get("rerank_score")
                        score_str = f"{score:.3f}" if score is not None else "n/a"
                        st.markdown(
                            f"**{source['source']}**, p.{source['page_number']} "
                            f"(rerank score: {score_str})\n\n> {source['snippet']}"
                        )
