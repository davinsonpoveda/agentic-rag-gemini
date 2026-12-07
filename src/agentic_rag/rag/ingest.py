from dataclasses import dataclass

from agentic_rag.config import Settings
from agentic_rag.llm import LLMClient
from agentic_rag.rag.loader import build_chunks, load_documents
from agentic_rag.rag.vectorstore import VectorStore


@dataclass(frozen=True)
class IngestStats:
    documents: int
    chunks: int


def build_index(client: LLMClient, settings: Settings) -> tuple[VectorStore, IngestStats]:
    """Load, chunk and embed the documents, persist the index and return it."""
    documents = load_documents(settings.docs_dir)
    chunks = build_chunks(documents, settings.chunk_size, settings.chunk_overlap)
    store = VectorStore()
    if chunks:
        store.add(chunks, client.embed_documents([c.text for c in chunks]))
        store.save(settings.index_dir)
    return store, IngestStats(documents=len(documents), chunks=len(chunks))
