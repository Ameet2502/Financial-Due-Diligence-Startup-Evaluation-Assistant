"""Builds the Postgres full-text query for the keyword half of hybrid search.

The question's words are OR-ed together (`burn | rate | runway`), so a long
question still matches chunks that contain only some of its words; chunks
matching more words rank higher (like BM25). Only [a-z0-9] terms are kept,
so user input can never inject tsquery syntax.
"""

from __future__ import annotations

import re

_TERM = re.compile(r"[a-z0-9]+")
_MAX_TERMS = 32
# Postgres' english config drops stop words itself; this short list just
# avoids sending obviously useless terms.
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "in", "on", "for", "to", "and",
    "or", "what", "which", "who", "how", "does", "do", "did", "this", "that", "it", "its",
    "with", "as", "by", "at", "from", "me", "tell", "about", "please", "can", "you",
}


def build_keyword_query(question: str) -> str:
    terms: list[str] = []
    for term in _TERM.findall(question.lower()):
        if term in _STOP or term in terms or (len(term) == 1 and not term.isdigit()):
            continue
        terms.append(term)
        if len(terms) >= _MAX_TERMS:
            break
    return " | ".join(terms)
