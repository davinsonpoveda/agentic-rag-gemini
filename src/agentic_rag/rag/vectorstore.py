import json
from pathlib import Path

import numpy as np

from agentic_rag.rag.types import Chunk, RetrievedChunk

_VECTORS_FILE = "vectors.npy"
_CHUNKS_FILE = "chunks.json"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class VectorStore:
    """Minimal in-memory cosine-similarity store persisted as ``.npy`` + JSON.

    Brute-force search over a normalised matrix is exact and fast enough for tens of thousands of
    chunks; for larger corpora swap this class for pgvector/Qdrant/etc. behind the same interface.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        new = _normalize(np.asarray(vectors, dtype=np.float32))
        if len(self._chunks) and new.shape[1] != self._matrix.shape[1]:
            raise ValueError("embedding dimension mismatch with the existing index")
        self._matrix = new if not len(self._chunks) else np.vstack([self._matrix, new])
        self._chunks.extend(chunks)

    def search(self, vector: list[float], k: int) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        query = _normalize(np.asarray(vector, dtype=np.float32)[None, :])[0]
        if query.shape[0] != self._matrix.shape[1]:
            raise ValueError("query dimension does not match the index")
        scores = self._matrix @ query
        top = np.argsort(-scores)[:k]
        return [RetrievedChunk(self._chunks[i], float(scores[i])) for i in top]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / _VECTORS_FILE, self._matrix)
        payload = [{"id": c.id, "source": c.source, "text": c.text} for c in self._chunks]
        (directory / _CHUNKS_FILE).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        store = cls()
        vectors_path, chunks_path = directory / _VECTORS_FILE, directory / _CHUNKS_FILE
        if not (vectors_path.is_file() and chunks_path.is_file()):
            return store
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        store._chunks = [Chunk(**item) for item in raw]
        store._matrix = np.load(vectors_path)
        return store
