"""LLM access layer.

The rest of the app depends on the small :class:`LLMClient` protocol, not on the Gemini SDK.
That keeps the graph and RAG code testable offline (tests inject a fake) and makes it trivial to
swap providers.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Protocol, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from agentic_rag.config import Settings
from agentic_rag.errors import ConfigurationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

EMBED_BATCH_SIZE = 50
RETRYABLE_CODES = {429, 500, 503, 504}


class LLMClient(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def generate(self, prompt: str, *, system: str | None = None) -> str: ...

    def generate_structured(self, prompt: str, schema: type[T]) -> T: ...


class GeminiClient:
    """Gemini via the unified ``google-genai`` SDK.

    The same code path serves the free-tier Developer API (API key) and Vertex AI
    (Application Default Credentials); only the client construction differs.
    """

    def __init__(self, settings: Settings, *, max_retries: int = 4) -> None:
        self._settings = settings
        self._max_retries = max_retries
        self._client = self._build_client(settings)

    @staticmethod
    def _build_client(settings: Settings) -> genai.Client:
        if settings.google_genai_use_vertexai:
            if not settings.google_cloud_project:
                raise ConfigurationError("GOOGLE_CLOUD_PROJECT is required for Vertex AI")
            return genai.Client(
                vertexai=True,
                project=settings.google_cloud_project,
                location=settings.google_cloud_location,
            )
        if not settings.google_api_key:
            raise ConfigurationError(
                "GOOGLE_API_KEY is not set. Create a free key at https://aistudio.google.com/apikey"
            )
        return genai.Client(api_key=settings.google_api_key)

    # -- embeddings ---------------------------------------------------------------------------

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            vectors.extend(self._embed(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], *, task_type: str) -> list[list[float]]:
        response = self._retry(
            lambda: self._client.models.embed_content(
                model=self._settings.embedding_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self._settings.embedding_dimensions,
                ),
            )
        )
        return [list(e.values) for e in response.embeddings or []]

    # -- generation ---------------------------------------------------------------------------

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        response = self._retry(
            lambda: self._client.models.generate_content(
                model=self._settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.2),
            )
        )
        return (response.text or "").strip()

    def generate_structured(self, prompt: str, schema: type[T]) -> T:
        response = self._retry(
            lambda: self._client.models.generate_content(
                model=self._settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.0,
                ),
            )
        )
        return schema.model_validate_json(response.text or "{}")

    # -- resilience ---------------------------------------------------------------------------

    def _retry(self, call: Callable[[], R]) -> R:
        """Exponential backoff for rate limits / transient errors (common on the free tier)."""
        delay = 2.0
        for attempt in range(self._max_retries + 1):
            try:
                return call()
            except errors.APIError as exc:
                if exc.code not in RETRYABLE_CODES or attempt == self._max_retries:
                    raise
                logger.warning("Gemini error %s, retrying in %.0fs", exc.code, delay)
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")
