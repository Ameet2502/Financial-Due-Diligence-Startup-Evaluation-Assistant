"""Optional live web search (Tavily), for questions that need current
market context beyond the uploaded documents. Off unless configured, and
only used when the user ticks "include web results" for a question."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from app.core.config import Settings
from app.core.errors import UpstreamError

logger = logging.getLogger(__name__)


@dataclass
class WebResult:
    title: str
    url: str
    content: str


class WebSearch(ABC):
    enabled = True

    @abstractmethod
    def search(self, query: str, max_results: int) -> list[WebResult]: ...


class DisabledWebSearch(WebSearch):
    enabled = False

    def search(self, query: str, max_results: int) -> list[WebResult]:
        return []


class TavilySearch(WebSearch):
    def __init__(self, api_key: str) -> None:
        self._client = httpx.Client(
            base_url="https://api.tavily.com",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20.0,
        )

    def search(self, query: str, max_results: int) -> list[WebResult]:
        try:
            resp = self._client.post(
                "/search",
                json={"query": query[:400], "max_results": max_results, "search_depth": "basic"},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.error("web search failed", exc_info=True)
            raise UpstreamError("Web search failed.") from exc
        return [
            WebResult(r.get("title") or r.get("url", ""), r.get("url", ""), (r.get("content") or "")[:2000])
            for r in resp.json().get("results", [])
            if r.get("url")
        ]


class FakeWebSearch(WebSearch):
    def search(self, query: str, max_results: int) -> list[WebResult]:
        return [WebResult("Example market note", "https://example.com/note", f"Web context about {query}.")]


def build_web_search(settings: Settings) -> WebSearch:
    if settings.web_search_provider == "tavily":
        return TavilySearch(settings.tavily_api_key.get_secret_value())
    if settings.web_search_provider == "fake":
        return FakeWebSearch()
    return DisabledWebSearch()
