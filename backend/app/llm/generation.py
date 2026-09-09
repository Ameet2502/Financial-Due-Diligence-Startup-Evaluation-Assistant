"""Ollama chat client wrapper (Llama-3 by default) for answer synthesis."""

import logging
from collections.abc import Iterator

from langchain_ollama import ChatOllama

from app.core.exceptions import GenerationError
from app.llm.prompts import QA_PROMPT, format_context

logger = logging.getLogger(__name__)


class GenerationClient:
    def __init__(self, model: str, base_url: str, temperature: float) -> None:
        llm = ChatOllama(model=model, base_url=base_url, temperature=temperature)
        self._chain = QA_PROMPT | llm

    def generate(self, question: str, context_chunks: list[tuple[str, int, str]]) -> str:
        try:
            response = self._chain.invoke(
                {"question": question, "context": format_context(context_chunks)}
            )
            return response.content
        except Exception as exc:  # noqa: BLE001
            logger.error("Generation failed for question %r: %s", question, exc)
            raise GenerationError(str(exc)) from exc

    def stream(self, question: str, context_chunks: list[tuple[str, int, str]]) -> Iterator[str]:
        try:
            for chunk in self._chain.stream(
                {"question": question, "context": format_context(context_chunks)}
            ):
                yield chunk.content
        except Exception as exc:  # noqa: BLE001
            logger.error("Streaming generation failed for question %r: %s", question, exc)
            raise GenerationError(str(exc)) from exc
