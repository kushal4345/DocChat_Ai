"""
===============================================================================
TOKEN COUNTING & CONTEXT-WINDOW BUDGETING
===============================================================================
RAG Learning Note:
LLMs do not process characters or words — they process *tokens* (subword pieces,
roughly ~4 characters or ~0.75 words in English).

Why accurate token counting matters in Production RAG:
1. Chunking: Target chunk sizes (e.g., 350 child tokens / 1400 parent tokens)
   must be measured in tokens so embedding models (often capped at 512–8192
   tokens) never silently truncate the tail of a chunk.
2. Context Budgeting: Retrieved chunks + system prompt + chat history + output
   headroom must strictly fit within the model's context budget.
3. Long-Document Summarization: Map-Reduce batches must pack as much text as
   possible into each batch *without* exceeding the map token budget.

We use `tiktoken` (`cl100k_base`) with a graceful whitespace fallback in case
BPE vocabulary files cannot be downloaded in an air-gapped environment.
===============================================================================
"""

from __future__ import annotations

import math
from functools import lru_cache


@lru_cache(maxsize=1)
def _get_encoding():
    """Load tiktoken's cl100k_base BPE encoder, falling back to None if offline."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Count tokens accurately using tiktoken (or deterministic heuristic fallback)."""
    if not text:
        return 0
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # Heuristic fallback: ~1.3 tokens per whitespace-delimited word or len/4 chars
    words = len(text.split())
    chars = math.ceil(len(text) / 4)
    return max(words, chars)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text cleanly so it never exceeds `max_tokens`."""
    if max_tokens <= 0 or not text:
        return ""
    enc = _get_encoding()
    if enc is not None:
        tokens = enc.encode(text, disallowed_special=())
        if len(tokens) <= max_tokens:
            return text
        return enc.decode(tokens[:max_tokens])

    # Fallback approximation
    approx_chars = max_tokens * 4
    return text[:approx_chars] if len(text) > approx_chars else text


def split_by_token_window(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """
    Slice text into exact token-sized windows with configurable overlap.

    Overlap ensures that facts straddling a boundary appear intact in at least
    one adjacent chunk.
    """
    if not text.strip():
        return []
    safe_overlap = min(chunk_overlap, max(0, chunk_size - 1))
    step = max(1, chunk_size - safe_overlap)

    enc = _get_encoding()
    if enc is not None:
        tokens = enc.encode(text, disallowed_special=())
        if len(tokens) <= chunk_size:
            return [text.strip()]
        windows: list[str] = []
        for start in range(0, len(tokens), step):
            window_tokens = tokens[start : start + chunk_size]
            decoded = enc.decode(window_tokens).strip()
            if decoded:
                windows.append(decoded)
            if start + chunk_size >= len(tokens):
                break
        return windows

    # Fallback: word-based windowing
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()]
    windows = []
    for start in range(0, len(words), step):
        segment = " ".join(words[start : start + chunk_size]).strip()
        if segment:
            windows.append(segment)
        if start + chunk_size >= len(words):
            break
    return windows
