from pathlib import Path

from agentic_rag.rag.chunking import split_text
from agentic_rag.rag.types import Chunk

SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents(docs_dir: Path) -> dict[str, str]:
    """Read every supported file under ``docs_dir``; keys are paths relative to it."""
    if not docs_dir.is_dir():
        return {}
    return {
        path.relative_to(docs_dir).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(docs_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    }


def build_chunks(documents: dict[str, str], chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in documents.items():
        for i, piece in enumerate(split_text(text, chunk_size, overlap)):
            chunks.append(Chunk(id=f"{source}#{i}", source=source, text=piece))
    return chunks
