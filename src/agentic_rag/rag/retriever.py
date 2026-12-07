from agentic_rag.llm import LLMClient
from agentic_rag.rag.types import RetrievedChunk
from agentic_rag.rag.vectorstore import VectorStore


class Retriever:
    def __init__(self, client: LLMClient, store: VectorStore, top_k: int) -> None:
        self._client = client
        self._store = store
        self._top_k = top_k

    def search(self, query: str) -> list[RetrievedChunk]:
        return self._store.search(self._client.embed_query(query), self._top_k)
