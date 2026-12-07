from langgraph.graph import END, START, StateGraph

from agentic_rag.graph.nodes import Nodes
from agentic_rag.graph.state import GraphState
from agentic_rag.llm import LLMClient
from agentic_rag.rag.retriever import Retriever


def build_graph(client: LLMClient, retriever: Retriever, *, max_rewrites: int = 1):
    """Assemble and compile the agentic RAG graph.

    ::

        START -> route --(small talk)--> direct_answer -> END
                   |
                   v
               retrieve -> grade --(relevant)--------------> generate -> END
                   ^          |
                   |          +--(not relevant, retries left)--> rewrite --+
                   |          |                                            |
                   +----------+--------------------------------------------+
                              |
                              +--(not relevant, no retries)--> fallback -> END
    """
    nodes = Nodes(client, retriever)

    def after_route(state: GraphState) -> str:
        return "retrieve" if state["needs_retrieval"] else "direct_answer"

    def after_grade(state: GraphState) -> str:
        if state["relevant"]:
            return "generate"
        return "rewrite" if state["rewrites"] < max_rewrites else "fallback"

    graph = StateGraph(GraphState)
    graph.add_node("route", nodes.route)
    graph.add_node("direct_answer", nodes.direct_answer)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("rewrite", nodes.rewrite)
    graph.add_node("generate", nodes.generate)
    graph.add_node("fallback", nodes.fallback)

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, ["retrieve", "direct_answer"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "fallback"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("direct_answer", END)
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()
