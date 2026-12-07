import threading
from dataclasses import dataclass

from agentic_rag.config import Settings
from agentic_rag.errors import IndexNotReadyError
from agentic_rag.graph.builder import build_graph
from agentic_rag.llm import GeminiClient, LLMClient
from agentic_rag.rag.ingest import IngestStats, build_index
from agentic_rag.rag.retriever import Retriever
from agentic_rag.rag.types import RetrievedChunk
from agentic_rag.rag.vectorstore import VectorStore


@dataclass(frozen=True)
class AskResult:
    answer: str
    sources: list[RetrievedChunk]
    trace: list[str]


class AgentService:
    """Owns the LLM client, the vector index and the compiled graph.

    The Gemini client is created lazily so the API can boot (and serve ``/health``) without
    credentials; a missing key only surfaces when a request actually needs the model.
    """

    def __init__(self, settings: Settings, client: LLMClient | None = None) -> None:
        self.settings = settings
        self._client = client
        self._lock = threading.Lock()
        self._store = VectorStore.load(settings.index_dir)
        self._graph = None

    @property
    def index_size(self) -> int:
        return len(self._store)

    def _get_client(self) -> LLMClient:
        if self._client is None:
            self._client = GeminiClient(self.settings)
        return self._client

    def _get_graph(self):
        if self._graph is None:
            retriever = Retriever(self._get_client(), self._store, self.settings.top_k)
            self._graph = build_graph(
                self._get_client(), retriever, max_rewrites=self.settings.max_rewrites
            )
        return self._graph

    def reindex(self) -> IngestStats:
        store, stats = build_index(self._get_client(), self.settings)
        with self._lock:
            self._store = store
            self._graph = None  # rebuilt lazily against the new store
        return stats

    def ask(self, question: str) -> AskResult:
        if not len(self._store):
            raise IndexNotReadyError("The index is empty. Ingest documents first.")
        with self._lock:
            graph = self._get_graph()
        state = graph.invoke({"question": question})
        return AskResult(
            answer=state["answer"],
            sources=state.get("sources", []),
            trace=state.get("trace", []),
        )
