"""BM25 sparse keyword retriever, persisted to disk between ingestion runs.

A due-diligence corpus for one deal is a handful of documents, not a
web-scale index, so an in-memory `rank_bm25.BM25Okapi` rebuilt on each
ingestion and pickled to disk is the right level of complexity - no
separate search service to operate.
"""

import logging
import os
import pickle
import re

from rank_bm25 import BM25Okapi

from app.models.domain import ChildChunk, RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    def __init__(self, index_dir: str) -> None:
        self._index_dir = index_dir
        self._index_path = os.path.join(index_dir, "bm25_index.pkl")
        os.makedirs(index_dir, exist_ok=True)
        self._chunks: list[ChildChunk] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self._index_path):
            logger.info("No existing BM25 index at %s; starting empty.", self._index_path)
            return
        with open(self._index_path, "rb") as fh:
            self._chunks = pickle.load(fh)
        self._rebuild()
        logger.info(
            "Loaded BM25 index with %d chunks from %s.", len(self._chunks), self._index_path
        )

    def _rebuild(self) -> None:
        tokenized_corpus = [_tokenize(chunk.text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def add_chunks(self, chunks: list[ChildChunk]) -> None:
        if not chunks:
            return
        self._chunks.extend(chunks)
        self._rebuild()
        with open(self._index_path, "wb") as fh:
            pickle.dump(self._chunks, fh)
        logger.info(
            "Added %d chunks to BM25 index (total=%d); persisted to %s.",
            len(chunks),
            len(self._chunks),
            self._index_path,
        )

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if self._bm25 is None or not self._chunks:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        # Deliberately not filtering on `scores[i] > 0`: classic BM25 IDF
        # goes negative for a term that appears in *most* of the corpus
        # (e.g. "revenue" across a handful of financial filings, where
        # nearly every document mentions it) - a real, expected shape for
        # a small due-diligence corpus, not a sign of "no match". Rank
        # order among the top-k is still meaningful even when the raw
        # score is negative; RRF fusion (see hybrid_retriever.py) only
        # uses each result's rank, not its absolute score.
        results = [
            RetrievedChunk(chunk=self._chunks[i], sparse_score=float(scores[i]))
            for i in ranked_indices
        ]
        logger.debug(
            "Sparse (BM25) retrieval returned %d candidates for query %r.", len(results), query
        )
        return results
