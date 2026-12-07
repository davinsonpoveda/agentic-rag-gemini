import pytest

from agentic_rag.rag.chunking import split_text


def test_short_text_is_a_single_chunk():
    assert split_text("hello world", 100, 10) == ["hello world"]


def test_paragraphs_are_packed_up_to_chunk_size():
    text = "\n\n".join(["a" * 40] * 5)
    chunks = split_text(text, 100, 0)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) == 3  # 2 + 2 + 1 paragraphs


def test_long_paragraph_is_split_with_overlap():
    text = "x" * 250
    chunks = split_text(text, 100, 20)
    assert all(len(c) <= 100 for c in chunks)
    assert len(chunks) == 3
    assert chunks[0][-20:] == chunks[1][:20]


def test_overlap_carries_context_between_chunks():
    text = "alpha beta gamma delta.\n\nepsilon zeta eta theta."
    chunks = split_text(text, 40, 12)
    assert len(chunks) == 2
    assert "delta." in chunks[1]


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)
