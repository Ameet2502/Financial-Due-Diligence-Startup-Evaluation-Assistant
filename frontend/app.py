"""FinanceRAG web app (Streamlit).

Log in -> upload deal documents -> ask questions -> get streamed answers
with numbered citations to exact pages.
"""

from __future__ import annotations

import streamlit as st

import auth
from api_client import ApiClient, ApiError

st.set_page_config(page_title="FinanceRAG", page_icon="📊", layout="wide")

STATUS_BADGE = {"pending": "🕒 queued", "processing": "⚙️ processing", "ready": "✅ ready", "failed": "❌ failed"}

# ----------------------------------------------------------------------------- session helpers


def current_token() -> str | None:
    if auth.AUTH_DISABLED:
        return None
    session: auth.Session | None = st.session_state.get("session")
    if session is None:
        return None
    if session.needs_refresh:
        try:
            session = auth.refresh(session)
            st.session_state.session = session
        except auth.AuthError:
            st.session_state.pop("session", None)
            return None
    return session.access_token


def api() -> ApiClient:
    return ApiClient(current_token())


def logged_in() -> bool:
    return auth.AUTH_DISABLED or current_token() is not None


# ----------------------------------------------------------------------------- login page


def login_page() -> None:
    st.title("📊 FinanceRAG")
    st.caption("Due-diligence answers from your own documents, with citations to the exact page.")
    login_tab, signup_tab = st.tabs(["Log in", "Create account"])
    with login_tab, st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            try:
                st.session_state.session = auth.sign_in(email.strip(), password)
                st.rerun()
            except auth.AuthError as exc:
                st.error(str(exc))
    with signup_tab, st.form("signup"):
        email = st.text_input("Email", key="su_email")
        password = st.text_input("Password (min 8 characters)", type="password", key="su_pw")
        if st.form_submit_button("Create account"):
            if len(password) < 8:
                st.error("Use at least 8 characters.")
            else:
                try:
                    session = auth.sign_up(email.strip(), password)
                    if session:
                        st.session_state.session = session
                        st.rerun()
                    st.success("Account created. Check your email to confirm it, then log in.")
                except auth.AuthError as exc:
                    st.error(str(exc))


# ----------------------------------------------------------------------------- documents


def upload_section() -> None:
    files = st.file_uploader(
        "Upload PDFs (filings, memos, decks)", type=["pdf"], accept_multiple_files=True,
        key=f"uploader_{st.session_state.get('uploader_round', 0)}",
    )
    if files and st.button("Upload", type="primary", use_container_width=True):
        try:
            items = api().upload([(f.name, f.getvalue()) for f in files])
        except ApiError as exc:
            st.error(str(exc))
            return
        for item in items:
            if item.get("error"):
                st.error(f"{item['filename']}: {item['error']}")
            elif item.get("duplicate"):
                st.info(f"{item['filename']}: already uploaded.")
            else:
                st.success(f"{item['filename']}: queued for processing.")
        st.session_state.uploader_round = st.session_state.get("uploader_round", 0) + 1


def _act(action, document_id: str) -> None:  # noqa: ANN001
    try:
        action(document_id)
    except ApiError as exc:
        st.error(str(exc))
        return
    st.rerun(scope="fragment")


@st.fragment(run_every="5s")
def documents_panel() -> None:
    try:
        docs = api().list_documents()
    except ApiError as exc:
        if exc.status == 401:  # session no longer valid: back to the login page
            st.session_state.pop("session", None)
            st.rerun(scope="app")
        st.error(str(exc))
        return
    st.session_state.documents = docs
    if not docs:
        st.caption("No documents yet.")
        return
    for doc in docs:
        cols = st.columns([5, 1], vertical_alignment="center")
        label = f"**{doc['filename']}**  \n{STATUS_BADGE.get(doc['status'], doc['status'])}"
        if doc["status"] == "ready":
            label += f" · {doc['page_count']} pages · {doc['num_chunks']} chunks"
        cols[0].markdown(label)
        if doc["status"] == "failed":
            cols[0].caption(doc.get("error") or "")
            if cols[1].button("Retry", key=f"retry_{doc['id']}", icon=":material/refresh:", type="tertiary"):
                _act(api().retry, doc["id"])
        if cols[1].button("", key=f"del_{doc['id']}", icon=":material/delete:", type="tertiary",
                          help="Delete this document and all its data"):
            _act(api().delete, doc["id"])


# ----------------------------------------------------------------------------- chat


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            if s["kind"] == "web":
                st.markdown(f"**[{s['number']}] 🌐 [{s['title']}]({s['url']})**")
            else:
                pages = (f"p.{s['page_start']}" if s["page_start"] == s["page_end"]
                         else f"pp.{s['page_start']}-{s['page_end']}")
                st.markdown(f"**[{s['number']}] {s['title']}, {pages}**")
            st.caption(s["snippet"][:600] + ("…" if len(s["snippet"]) > 600 else ""))


def chat_section(web_available: bool) -> None:
    st.session_state.setdefault("messages", [])
    ready_docs = [d for d in st.session_state.get("documents", []) if d["status"] == "ready"]

    with st.sidebar:
        st.divider()
        st.subheader("Answer settings")
        selected = st.multiselect(
            "Search only these documents (optional)",
            options=[d["id"] for d in ready_docs],
            format_func=lambda i: next(d["filename"] for d in ready_docs if d["id"] == i),
        )
        use_web = st.toggle("Include live web results", value=False, disabled=not web_available,
                            help=None if web_available else "Web search is not configured on the server.")
        top_k = st.slider("Sources per answer", 1, 10, 5)
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_sources(msg.get("sources", []))

    question = st.chat_input("Ask about your documents, e.g. 'What is the net burn and runway?'")
    if not question:
        return
    if not ready_docs and not use_web:
        st.warning("Upload a document and wait until it shows ✅ ready.")
        return

    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages if m.get("content", "").strip()][-12:]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    payload = {"question": question, "history": history, "use_web": use_web, "top_k": top_k,
               "document_ids": selected or None}
    state: dict = {"sources": [], "error": None, "done": None}

    def tokens():  # yields answer text while recording the other events
        for event in api().stream_answer(payload):
            if event["type"] == "sources":
                state["sources"] = event["sources"]
            elif event["type"] == "token":
                yield event["text"]
            elif event["type"] == "done":
                state["done"] = event
            elif event["type"] == "error":
                state["error"] = event["detail"]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                answer = st.write_stream(tokens())
        except ApiError as exc:
            answer, state["error"] = "", str(exc)
            if exc.status == 401:
                st.session_state.pop("session", None)
        if state["error"]:
            st.error(state["error"])
            answer = answer or f"⚠️ {state['error']}"
        render_sources(state["sources"])
        if state["done"]:
            t = state["done"]["timings_ms"]
            st.caption(f"{state['done']['model']} · {t.get('total', 0) / 1000:.1f}s")
    answer = answer if isinstance(answer, str) and answer.strip() else "(no answer)"
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": state["sources"]})


# ----------------------------------------------------------------------------- layout


def main() -> None:
    if not logged_in():
        login_page()
        return

    ready = api().ready()
    with st.sidebar:
        st.title("📊 FinanceRAG")
        session = st.session_state.get("session")
        if session:
            st.caption(f"Signed in as {session.email}")
            if st.button("Log out"):
                auth.sign_out(session)
                st.session_state.clear()
                st.rerun()
        if ready.get("status") != "ok":
            st.error("The server is starting or unreachable. Free hosting can take up to a minute to wake.")
        st.subheader("Documents")
        upload_section()
        documents_panel()

    st.header("Ask your documents")
    st.caption("Answers cite sources like [1]; open Sources to check the exact page.")
    chat_section(web_available=bool(ready.get("web_search")))


main()
