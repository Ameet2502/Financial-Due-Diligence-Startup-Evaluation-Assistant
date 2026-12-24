"""Chat model client for any OpenAI-compatible API.

Default is Google Gemini through its OpenAI-compatible endpoint, but the
same code works for OpenAI, Groq, OpenRouter, Together, or a self-hosted
Ollama (`http://host:11434/v1`) by changing LLM_BASE_URL / LLM_MODEL /
LLM_API_KEY. The SDK retries 429 and 5xx responses with backoff.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

import openai

from app.core.config import Settings
from app.core.errors import AI_LIMIT_DETAIL, UpstreamError

logger = logging.getLogger(__name__)

Message = dict[str, str]

CUT_OFF_NOTE = "\n\n*(This answer was cut off before it finished. Ask again, or ask a narrower question.)*"


def _upstream_error(exc: openai.APIError) -> UpstreamError:
    if isinstance(exc, openai.RateLimitError):
        return UpstreamError(AI_LIMIT_DETAIL)
    return UpstreamError(f"The language model request failed ({type(exc).__name__}).")


class ChatModel(ABC):
    model: str

    @abstractmethod
    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> str: ...

    @abstractmethod
    def stream(self, messages: list[Message]) -> Iterator[str]: ...


class OpenAICompatibleChat(ChatModel):
    def __init__(self, settings: Settings) -> None:
        self.model = settings.llm_model
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_output_tokens
        self._client = openai.OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
        )

    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self._temperature,
                max_tokens=max_tokens or self._max_tokens,
            )
        except openai.APIError as exc:
            logger.error("llm call failed", extra={"error": type(exc).__name__})
            raise _upstream_error(exc) from exc
        return (resp.choices[0].message.content or "").strip()

    def stream(self, messages: list[Message]) -> Iterator[str]:
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                stream=True,
            )
            finish: str | None = None
            for event in stream:
                if not event.choices:
                    continue
                choice = event.choices[0]
                finish = choice.finish_reason or finish
                if choice.delta and choice.delta.content:
                    yield choice.delta.content
            if finish in (None, "length"):  # connection dropped, or hit the token limit
                logger.warning("llm answer incomplete", extra={"finish_reason": finish})
                yield CUT_OFF_NOTE
        except openai.APIError as exc:
            logger.error("llm stream failed", extra={"error": type(exc).__name__})
            raise _upstream_error(exc) from exc


class FakeChat(ChatModel):
    """Deterministic stand-in for tests: rewrites return the question, and
    answers quote the first source with a citation."""

    model = "fake-llm"

    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> str:
        last = messages[-1]["content"]
        if "STANDALONE QUESTION" in messages[0]["content"]:
            match = re.search(r"Follow-up question:\s*(.+)", last, re.S)
            return (match.group(1) if match else last).strip()
        return "".join(self.stream(messages))

    def stream(self, messages: list[Message]) -> Iterator[str]:
        prompt = messages[-1]["content"]
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n\[2\]|\n\nQuestion:|$)", prompt, re.S)
        if not match:
            yield "I don't have enough information in the provided documents to answer that."
            return
        snippet = " ".join(re.sub(r"</?source>", " ", match.group(1)).split())[:300]
        for word in f"According to the documents: {snippet} [1]".split(" "):
            yield word + " "


def build_chat_model(settings: Settings) -> ChatModel:
    if settings.llm_provider == "fake":
        return FakeChat()
    return OpenAICompatibleChat(settings)
