"""Parent-child chunking.

* Children (small, ~350 tokens) are embedded and searched. They never cross
  a page boundary, so every search hit has an exact page number, and they
  fit inside the reranker's 512-token window together with the question.
* Parents (large, ~1500 tokens) group consecutive pages and are what the LLM
  reads. Each parent records its page range for accurate citations.
* Tables are never cut mid-row: a table is its own parent; if it is too big,
  it is split by rows with the caption and header row repeated in every piece,
  so "in thousands" and the column names are never separated from the figures.
"""

from __future__ import annotations

import uuid

from app.llm.tokens import count_tokens, split_tokens
from app.models import ChildChunk, ContentType, PageBlock, ParentChunk


class ParentChildChunker:
    def __init__(self, *, child_tokens: int, child_overlap: int, parent_tokens: int) -> None:
        if child_overlap >= child_tokens:
            raise ValueError("child_overlap must be smaller than child_tokens")
        if parent_tokens < child_tokens:
            raise ValueError("parent_tokens must be at least child_tokens")
        self.child_tokens = child_tokens
        self.child_overlap = child_overlap
        self.parent_tokens = parent_tokens

    # ------------------------------------------------------------------ public

    def split(self, blocks: list[PageBlock]) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        buffer: list[tuple[int, str]] = []  # (page, text) narrative pieces for the open parent
        buffered = 0

        def flush() -> None:
            nonlocal buffered
            if not buffer:
                return
            parent_id = uuid.uuid4()
            text = "\n\n".join(t for _, t in buffer)
            parents.append(
                ParentChunk(parent_id, text, ContentType.NARRATIVE, buffer[0][0], buffer[-1][0], count_tokens(text))
            )
            for page, piece_text in buffer:
                for child_text in split_tokens(piece_text, self.child_tokens, self.child_overlap):
                    children.append(self._child(parent_id, child_text, ContentType.NARRATIVE, page))
            buffer.clear()
            buffered = 0

        for block in blocks:
            if block.content_type == ContentType.TABLE:
                flush()
                self._add_table(block, parents, children)
                continue
            # A single page longer than a parent is split into parent-sized pieces.
            for piece in split_tokens(block.text, self.parent_tokens, 0):
                tokens = count_tokens(piece)
                if buffer and buffered + tokens > self.parent_tokens:
                    flush()
                buffer.append((block.page_number, piece))
                buffered += tokens
        flush()
        return parents, children

    # ------------------------------------------------------------------ helpers

    def _child(self, parent_id: uuid.UUID, text: str, kind: ContentType, page: int) -> ChildChunk:
        return ChildChunk(uuid.uuid4(), parent_id, text, kind, page, page, count_tokens(text))

    def _add_table(self, block: PageBlock, parents: list[ParentChunk], children: list[ChildChunk]) -> None:
        rows = [r for r in block.text.split("\n") if r.strip()]
        if not rows:
            return
        header, body = rows[0], rows[1:]
        if block.caption:
            header = f"{block.caption}\n{header}"
        for parent_rows in self._group_rows(header, body, self.parent_tokens):
            parent_text = "\n".join(parent_rows)
            parent_id = uuid.uuid4()
            parents.append(
                ParentChunk(parent_id, parent_text, ContentType.TABLE, block.page_number,
                            block.page_number, count_tokens(parent_text))
            )
            p_header, p_body = parent_rows[0], parent_rows[1:]
            for child_rows in self._group_rows(p_header, p_body, self.child_tokens):
                children.append(
                    self._child(parent_id, "\n".join(child_rows), ContentType.TABLE, block.page_number)
                )

    @staticmethod
    def _group_rows(header: str, body: list[str], limit: int) -> list[list[str]]:
        """Group rows into pieces under `limit` tokens, repeating the header.
        A single row longer than the limit becomes its own piece (never cut)."""
        if not body:
            return [[header]]
        groups: list[list[str]] = []
        current = [header]
        size = count_tokens(header)
        for row in body:
            row_tokens = count_tokens(row)
            if len(current) > 1 and size + row_tokens > limit:
                groups.append(current)
                current, size = [header], count_tokens(header)
            current.append(row)
            size += row_tokens
        groups.append(current)
        return groups
