import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from agentic_rag.rag.types import RetrievedChunk


class GraphState(TypedDict, total=False):
    question: str
    search_query: str
    needs_retrieval: bool
    documents: list[RetrievedChunk]
    relevant: bool
    rewrites: int
    answer: str
    sources: list[RetrievedChunk]
    # ``operator.add`` is a reducer: each node *appends* to the trace instead of replacing it.
    trace: Annotated[list[str], operator.add]


# Structured outputs the LLM must return at decision points of the graph.


class RouteDecision(BaseModel):
    needs_retrieval: bool = Field(
        description="True if answering requires the knowledge base, false for small talk."
    )
    reason: str = Field(description="One short sentence justifying the decision.")


class GradeDecision(BaseModel):
    relevant: bool = Field(description="True if the context can answer the question.")
    reason: str = Field(description="One short sentence justifying the decision.")


class RewrittenQuery(BaseModel):
    query: str = Field(description="A better search query for the knowledge base.")
