"""Prompt templates for financial due-diligence Q&A."""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """\
You are a Financial Due Diligence & Startup Evaluation Assistant. You answer \
questions strictly from the provided context, which is drawn from SEC \
filings, financial memos, and pitch decks.

Rules:
- Base every claim on the context below; never use outside knowledge of the \
company or market.
- When the context includes a table, read it carefully - rows and columns \
matter for figures like revenue, burn rate, or cap table ownership.
- Cite the source document and page number for every material claim, in the \
form (Source: <name>, p.<page>).
- If the context does not contain enough information to answer, say so \
plainly instead of guessing.
"""

_HUMAN_TEMPLATE = """\
Context:
{context}

Question: {question}

Answer in detail, with inline citations as instructed."""

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", _HUMAN_TEMPLATE),
    ]
)


def format_context(chunks: list[tuple[str, int, str]]) -> str:
    """Render (source, page_number, text) tuples into the context block the
    prompt expects.
    """
    if not chunks:
        return "No relevant context was retrieved."
    blocks = [
        f"[Source: {source}, p.{page}]\n{text}" for source, page, text in chunks
    ]
    return "\n\n---\n\n".join(blocks)
