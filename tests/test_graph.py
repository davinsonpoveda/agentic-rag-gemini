import pytest

from agentic_rag.graph.builder import build_graph
from agentic_rag.graph.state import GradeDecision, RewrittenQuery, RouteDecision
from agentic_rag.rag.ingest import build_index
from agentic_rag.rag.retriever import Retriever


@pytest.fixture
def make_graph(fake_llm, settings):
    store, _ = build_index(fake_llm, settings)

    def factory(max_rewrites: int = 1):
        retriever = Retriever(fake_llm, store, top_k=settings.top_k)
        return build_graph(fake_llm, retriever, max_rewrites=max_rewrites)

    return factory


def test_factual_question_is_answered_with_sources(make_graph):
    state = make_graph().invoke({"question": "Why do cats purr?"})
    assert state["answer"] == "Grounded answer [1]."
    assert state["sources"][0].chunk.source == "cats.md"
    assert [step.split(":")[0] for step in state["trace"]] == [
        "route",
        "retrieve",
        "grade",
        "generate",
    ]


def test_small_talk_skips_retrieval(make_graph, fake_llm):
    fake_llm.route = lambda _: RouteDecision(needs_retrieval=False, reason="greeting")
    state = make_graph().invoke({"question": "Hello!"})
    assert state["sources"] == []
    assert "retrieve" not in " ".join(state["trace"])
    assert "RewrittenQuery" not in fake_llm.calls


def test_irrelevant_context_triggers_rewrite_then_succeeds(make_graph, fake_llm):
    verdicts = iter([False, True])
    fake_llm.grade = lambda _: GradeDecision(relevant=next(verdicts), reason="stub")
    fake_llm.rewrite = lambda _: RewrittenQuery(query="rockets orbit propellant")

    state = make_graph().invoke({"question": "How do spacecraft get up there?"})

    steps = [step.split(":")[0] for step in state["trace"]]
    assert steps == ["route", "retrieve", "grade", "rewrite", "retrieve", "grade", "generate"]
    assert state["sources"][0].chunk.source == "rockets.md"


def test_gives_up_after_max_rewrites(make_graph, fake_llm):
    fake_llm.grade = lambda _: GradeDecision(relevant=False, reason="never relevant")
    state = make_graph(max_rewrites=1).invoke({"question": "Unrelated question"})

    assert state["trace"][-1] == "fallback"
    assert state["trace"].count("rewrite: 'rewritten'") == 1
    assert state["sources"] == []
    assert "could not find" in state["answer"]


def test_no_rewrites_allowed_goes_straight_to_fallback(make_graph, fake_llm):
    fake_llm.grade = lambda _: GradeDecision(relevant=False, reason="nope")
    state = make_graph(max_rewrites=0).invoke({"question": "Anything"})
    assert "RewrittenQuery" not in fake_llm.calls
    assert state["trace"][-1] == "fallback"
