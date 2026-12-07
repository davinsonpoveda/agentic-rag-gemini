from agentic_rag.graph import prompts
from agentic_rag.graph.state import (
    GradeDecision,
    GraphState,
    RewrittenQuery,
    RouteDecision,
)
from agentic_rag.llm import LLMClient
from agentic_rag.rag.retriever import Retriever
from agentic_rag.rag.types import RetrievedChunk


def format_context(documents: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{i}] ({d.chunk.source})\n{d.chunk.text}" for i, d in enumerate(documents, 1)
    )


class Nodes:
    """Graph nodes. Each takes the state and returns only the keys it wants to update."""

    def __init__(self, client: LLMClient, retriever: Retriever) -> None:
        self._client = client
        self._retriever = retriever

    def route(self, state: GraphState) -> GraphState:
        decision = self._client.generate_structured(
            prompts.ROUTE.format(question=state["question"]), RouteDecision
        )
        return {
            "needs_retrieval": decision.needs_retrieval,
            "search_query": state["question"],
            "rewrites": 0,
            "trace": [f"route: needs_retrieval={decision.needs_retrieval} ({decision.reason})"],
        }

    def direct_answer(self, state: GraphState) -> GraphState:
        answer = self._client.generate(state["question"], system=prompts.DIRECT_SYSTEM)
        return {"answer": answer, "sources": [], "trace": ["direct_answer"]}

    def retrieve(self, state: GraphState) -> GraphState:
        documents = self._retriever.search(state["search_query"])
        return {
            "documents": documents,
            "trace": [f"retrieve: {len(documents)} chunks for {state['search_query']!r}"],
        }

    def grade(self, state: GraphState) -> GraphState:
        documents = state["documents"]
        if not documents:  # nothing to grade, skip the LLM call
            return {"relevant": False, "trace": ["grade: no documents"]}
        decision = self._client.generate_structured(
            prompts.GRADE.format(
                question=state["question"], context=format_context(documents)
            ),
            GradeDecision,
        )
        return {
            "relevant": decision.relevant,
            "trace": [f"grade: relevant={decision.relevant} ({decision.reason})"],
        }

    def rewrite(self, state: GraphState) -> GraphState:
        rewritten = self._client.generate_structured(
            prompts.REWRITE.format(
                question=state["question"], search_query=state["search_query"]
            ),
            RewrittenQuery,
        )
        return {
            "search_query": rewritten.query,
            "rewrites": state["rewrites"] + 1,
            "trace": [f"rewrite: {rewritten.query!r}"],
        }

    def generate(self, state: GraphState) -> GraphState:
        documents = state["documents"]
        answer = self._client.generate(
            prompts.GENERATE.format(
                context=format_context(documents), question=state["question"]
            ),
            system=prompts.GENERATE_SYSTEM,
        )
        return {"answer": answer, "sources": documents, "trace": ["generate"]}

    def fallback(self, state: GraphState) -> GraphState:
        return {"answer": prompts.FALLBACK_ANSWER, "sources": [], "trace": ["fallback"]}
