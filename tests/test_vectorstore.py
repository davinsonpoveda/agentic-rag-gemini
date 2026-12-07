import pytest

from agentic_rag.rag.types import Chunk
from agentic_rag.rag.vectorstore import VectorStore


def make_store() -> VectorStore:
    store = VectorStore()
    store.add(
        [Chunk("a#0", "a", "x axis"), Chunk("b#0", "b", "y axis"), Chunk("c#0", "c", "diagonal")],
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    )
    return store


def test_search_ranks_by_cosine_similarity():
    results = make_store().search([0.9, 0.1], k=2)
    assert [r.chunk.id for r in results] == ["a#0", "c#0"]
    assert results[0].score > results[1].score


def test_scale_of_vectors_does_not_matter():
    store = make_store()
    assert store.search([100.0, 0.0], k=1)[0].chunk.id == "a#0"


def test_empty_store_returns_nothing():
    assert VectorStore().search([1.0, 0.0], k=3) == []


def test_save_and_load_roundtrip(tmp_path):
    make_store().save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded) == 3
    assert loaded.search([0.0, 1.0], k=1)[0].chunk.source == "b"


def test_load_from_missing_directory_gives_empty_store(tmp_path):
    assert len(VectorStore.load(tmp_path / "nope")) == 0


def test_dimension_mismatch_is_rejected():
    store = make_store()
    with pytest.raises(ValueError):
        store.add([Chunk("d#0", "d", "z")], [[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], k=1)
