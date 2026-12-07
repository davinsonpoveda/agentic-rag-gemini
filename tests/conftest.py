import re
import zlib
from collections.abc import Callable

import numpy as np
import pytest
from pydantic import BaseModel

from agentic_rag.config import Settings
from agentic_rag.graph.state import GradeDecision, RewrittenQuery, RouteDecision

DIM = 128


def hash_embed(text: str) -> list[float]:
    """Deterministic bag-of-words embedding: texts sharing words are close together."""
    vector = np.zeros(DIM, dtype=np.float32)
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        vector[zlib.crc32(token.encode()) % DIM] += 1.0
    return vector.tolist()


class FakeLLM:
    """Offline stand-in for GeminiClient. Structured decisions come from overridable callables."""

    def __init__(self) -> None:
        self.route: Callable[[str], RouteDecision] = lambda _: RouteDecision(
            needs_retrieval=True, reason="factual question"
        )
        self.grade: Callable[[str], GradeDecision] = lambda _: GradeDecision(
            relevant=True, reason="context matches"
        )
        self.rewrite: Callable[[str], RewrittenQuery] = lambda _: RewrittenQuery(query="rewritten")
        self.calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return hash_embed(text)

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append("generate")
        return "Grounded answer [1]."

    def generate_structured(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        self.calls.append(schema.__name__)
        handler = {
            RouteDecision: self.route,
            GradeDecision: self.grade,
            RewrittenQuery: self.rewrite,
        }[schema]
        return handler(prompt)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def settings(tmp_path) -> Settings:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "cats.md").write_text("Cats are small carnivorous mammals that purr.", encoding="utf-8")
    (docs / "rockets.md").write_text(
        "Rockets burn propellant to reach orbit.\n\nStaging drops empty tanks.", encoding="utf-8"
    )
    return Settings(
        _env_file=None,
        docs_dir=docs,
        index_dir=tmp_path / "index",
        chunk_size=200,
        chunk_overlap=20,
        top_k=2,
        max_rewrites=1,
    )
