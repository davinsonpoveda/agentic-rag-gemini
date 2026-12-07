import re


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most ``chunk_size`` characters.

    Paragraphs are packed together so chunks follow the document's structure; a paragraph longer
    than ``chunk_size`` is split with a sliding window. Consecutive chunks share up to ``overlap``
    characters so context is not lost at the boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    pieces: list[str] = []
    for paragraph in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not paragraph:
            continue
        if len(paragraph) <= chunk_size:
            pieces.append(paragraph)
        else:
            pieces.extend(_sliding_window(paragraph, chunk_size, overlap))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        current = piece
        tail = _overlap_tail(chunks[-1], overlap)
        if tail and len(f"{tail}\n\n{piece}") <= chunk_size:
            current = f"{tail}\n\n{piece}"
    if current:
        chunks.append(current)
    return chunks


def _sliding_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    step = chunk_size - overlap
    windows = []
    for start in range(0, len(text), step):
        windows.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return windows


def _overlap_tail(text: str, overlap: int) -> str:
    """Last ``overlap`` characters of ``text``, trimmed so they start on a word boundary."""
    if overlap == 0:
        return ""
    tail = text[-overlap:]
    first_space = tail.find(" ")
    return tail[first_space + 1 :].strip() if first_space != -1 else tail.strip()
