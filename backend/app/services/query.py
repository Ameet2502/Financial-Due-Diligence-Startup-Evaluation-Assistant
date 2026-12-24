"""Question answering pipeline.

  1. (follow-ups) rewrite into a standalone question using chat history
  2. embed the question
  3. hybrid search in Postgres (pgvector + full-text, fused with RRF)
  4. rerank the shortlist with a cross-encoder; if even the best chunk is below
     the calibrated relevance cut-off, stop: the documents are off-topic
  5. expand winners to parent sections, dedupe, fit a token budget
  6. (optional) add live web results
  7. generate a cited answer (streamed token by token); arithmetic is computed
     by code while streaming (app/answering/calculator.py)
  8. check every figure and citation in the finished answer against the sources
  9. write an audit record (question, sources, timings) to query_log

If no chunk matches or none is relevant enough, the LLM is not called: the user gets a clear message instead.
When chunks are found but do not contain the answer, the system prompt makes
the model say so rather than guess.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.answering.calculator import CalcStream
from app.answering.verify import AnswerChecks, check_answer
from app.core.config import Settings
from app.core.errors import AppError, ServiceUnavailableError
from app.db import repository as repo
from app.db.pool import connection
from app.llm.chat import ChatModel, Message
from app.llm.embeddings import EmbeddingProvider
from app.llm.prompts import build_answer_messages, build_rewrite_messages
from app.models import ContextSource, SearchHit
from app.retrieval.context import build_document_sources
from app.retrieval.keyword import build_keyword_query
from app.retrieval.reranker import Reranker
from app.services.websearch import WebSearch

logger = logging.getLogger(__name__)

EMPTY_ANSWER = "The model returned an empty answer. Please rephrase the question or try again."
NO_CONTEXT_ANSWER = (
    "I couldn't find anything relevant to that question in your documents. "
    "Try rephrasing, or check that the right documents are uploaded and finished processing."
)


@dataclass
class QueryInput:
    user_id: UUID
    question: str
    history: list[Message] = field(default_factory=list)
    document_ids: list[UUID] | None = None
    use_web: bool = False
    top_k: int | None = None


class Timer:
    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._start = time.perf_counter()

    def mark(self, name: str, since: float) -> float:
        now = time.perf_counter()
        self.timings[name] = round((now - since) * 1000, 1)
        return now

    def total(self) -> None:
        self.timings["total"] = round((time.perf_counter() - self._start) * 1000, 1)


def source_to_dict(src: ContextSource) -> dict[str, Any]:
    return {
        "number": src.number,
        "kind": src.kind,
        "title": src.title,
        "document_id": str(src.document_id) if src.document_id else None,
        "page_start": src.page_start,
        "page_end": src.page_end,
        "url": src.url,
        "score": round(src.score, 4) if src.score is not None else None,
        "snippet": src.content[:1500],
    }


class QueryService:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingProvider,
        reranker: Reranker,
        chat: ChatModel,
        web: WebSearch,
    ) -> None:
        self._s = settings
        self._embeddings = embeddings
        self._reranker = reranker
        self._chat = chat
        self._web = web
        self._slots = threading.BoundedSemaphore(settings.max_concurrent_queries)

    # ------------------------------------------------------------------ helpers

    def _clean_history(self, history: list[Message]) -> list[Message]:
        cleaned = [
            {"role": m["role"], "content": m["content"][:2000]}
            for m in history
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        return cleaned[-self._s.max_history_turns * 2 :]

    def _retrieve(self, q: QueryInput, search_question: str, timer: Timer) -> list[ContextSource]:
        t = time.perf_counter()
        vector = self._embeddings.embed_query(search_question)
        t = timer.mark("embed", t)
        with connection() as conn:  # connection released before the CPU-heavy rerank
            hits = repo.hybrid_search(
                conn,
                user_id=q.user_id,
                query_embedding=vector,
                keyword_query=build_keyword_query(search_question),
                match_count=self._s.retrieval_candidates,
                document_ids=q.document_ids,
                semantic_weight=self._s.semantic_weight,
                keyword_weight=self._s.keyword_weight,
                rrf_k=self._s.rrf_k,
            )
        t = timer.mark("search", t)
        top = self._reranker.rerank(search_question, hits, q.top_k or self._s.rerank_top_k)
        t = timer.mark("rerank", t)
        if self._off_topic(top):
            return []
        with connection() as conn:
            parents = repo.get_parents(conn, q.user_id, list({h.parent_id for h in top}))
        sources = build_document_sources(top, parents, max_tokens=self._s.max_context_tokens)
        timer.mark("context", t)
        return sources

    def _off_topic(self, top: list[SearchHit]) -> bool:
        """True when even the best chunk is below the calibrated cut-off. Only the
        local cross-encoder has a calibrated scale, so other rerankers never stop here."""
        cutoff = self._s.min_relevance_score
        if cutoff is None or not top or not self._reranker.calibrated:
            return False
        best = top[0].rerank_score
        if best is None or best >= cutoff:
            return False
        logger.info("no relevant chunk", extra={"best_score": round(best, 3), "cutoff": cutoff})
        return True

    def _web_sources(self, question: str, start: int, timer: Timer) -> list[ContextSource]:
        t = time.perf_counter()
        results = self._web.search(question, self._s.web_search_max_results)
        timer.mark("web_search", t)
        return [
            ContextSource(number=start + i, kind="web", title=r.title, content=r.content, url=r.url)
            for i, r in enumerate(results)
        ]

    # ------------------------------------------------------------------ main entry

    def _run(self, q: QueryInput) -> Iterator[dict[str, Any]]:
        """Load shedding: past max_concurrent_queries, say "busy" at once rather
        than queueing until everything (uploads, document lists) stalls."""
        if not self._slots.acquire(blocking=False):
            raise ServiceUnavailableError("The server is busy right now. Please try again in a few seconds.")
        try:
            yield from self._pipeline(q)
        finally:
            self._slots.release()

    def _pipeline(self, q: QueryInput) -> Iterator[dict[str, Any]]:
        """Raises AppError on failure; always writes the audit log."""
        timer = Timer()
        history = self._clean_history(q.history)
        rewritten: str | None = None
        sources: list[ContextSource] = []
        answer_parts: list[str] = []
        status = "error"
        used_web = False
        checks = AnswerChecks("not_found")
        try:
            search_question = q.question
            if history:
                t = time.perf_counter()
                rewritten = self._chat.complete(build_rewrite_messages(q.question, history), max_tokens=200)
                timer.mark("rewrite", t)
                search_question = rewritten or q.question
            yield {"type": "meta", "rewritten_question": rewritten}

            sources = self._retrieve(q, search_question, timer)
            if q.use_web and self._web.enabled:
                sources += self._web_sources(search_question, len(sources) + 1, timer)
                used_web = True
            yield {"type": "sources", "sources": [source_to_dict(s) for s in sources]}

            if not sources:
                status = "no_context"
                answer_parts.append(NO_CONTEXT_ANSWER)
                yield {"type": "token", "text": NO_CONTEXT_ANSWER}
            else:
                t = time.perf_counter()
                calc = CalcStream()
                for token in self._chat.stream(build_answer_messages(q.question, sources, history)):
                    if text := calc.feed(token):
                        answer_parts.append(text)
                        yield {"type": "token", "text": text}
                if tail := calc.finish():
                    answer_parts.append(tail)
                    yield {"type": "token", "text": tail}
                timer.mark("generate", t)
                if not "".join(answer_parts).strip():  # e.g. a provider safety block
                    answer_parts = [EMPTY_ANSWER]
                    yield {"type": "token", "text": EMPTY_ANSWER}
                else:
                    checks = check_answer("".join(answer_parts), search_question,
                                          [f"{s.title}\n{s.content}" for s in sources], calc.calculations)
                status = "no_context" if checks.status == "not_found" else "ok"
            timer.total()
            yield {"type": "done", "answer": "".join(answer_parts), "timings_ms": timer.timings,
                   "checks": checks.to_dict(), "model": self._chat.model, "reranker": self._reranker.name}
        finally:
            timer.total()
            self._audit(q, rewritten, "".join(answer_parts), sources, timer, used_web, status)

    def stream(self, q: QueryInput) -> Iterator[dict[str, Any]]:
        """For SSE: failures become a final `error` event instead of an exception."""
        try:
            yield from self._run(q)
        except AppError as exc:
            yield {"type": "error", "error": exc.code, "detail": exc.detail}
        except Exception:  # noqa: BLE001
            logger.exception("query pipeline failed")
            yield {"type": "error", "error": "internal_error", "detail": "Something went wrong answering that."}

    def answer(self, q: QueryInput) -> dict[str, Any]:
        """Non-streaming: returns the full result or raises AppError."""
        result: dict[str, Any] = {"rewritten_question": None, "sources": []}
        for event in self._run(q):
            if event["type"] == "meta":
                result["rewritten_question"] = event["rewritten_question"]
            elif event["type"] == "sources":
                result["sources"] = event["sources"]
            elif event["type"] == "done":
                result.update(answer=event["answer"], timings_ms=event["timings_ms"], checks=event["checks"],
                              model=event["model"], reranker=event["reranker"])
        return result

    def _audit(self, q: QueryInput, rewritten: str | None, answer: str, sources: list[ContextSource],
               timer: Timer, used_web: bool, status: str) -> None:
        try:
            with connection() as conn:
                repo.log_query(
                    conn,
                    user_id=q.user_id,
                    question=q.question,
                    rewritten=rewritten,
                    answer=answer or None,
                    sources=[{k: v for k, v in source_to_dict(s).items() if k != "snippet"} for s in sources],
                    timings_ms=timer.timings,
                    used_web=used_web,
                    model=self._chat.model,
                    status=status,
                )
        except Exception:  # noqa: BLE001 - auditing must never break answering
            logger.warning("failed to write query log", exc_info=True)
        logger.info("query answered", extra={"status": status, "timings_ms": timer.timings,
                                              "sources": len(sources), "used_web": used_web})
