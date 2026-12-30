"""
===============================================================================
ADVANCED CHUNKING ENGINE (All 5 Production RAG Chunking Concepts)
===============================================================================
RAG Learning Note:
Chunking is arguably the highest-leverage lever in a RAG system. Here we
implement ALL FIVE industry-standard chunking concepts side by side:

1. FIXED-SIZE WITH OVERLAP (`ChunkingStrategy.FIXED`):
   Baseline approach — cuts text every N tokens with O overlap tokens.
   Pros: Uniform sizes, fast. Cons: Can cut paragraphs/arguments mid-thought.

2. RECURSIVE STRUCTURE-AWARE SPLITTING (`ChunkingStrategy.RECURSIVE`):
   Tries splitting along natural human boundaries in priority order:
   Markdown headings -> Blank-line paragraphs -> Newlines -> Sentences -> Tokens.
   Merges adjacent small pieces up to `chunk_size` with smart overlap.

3. SEMANTIC CHUNKING (`ChunkingStrategy.SEMANTIC`):
   Splits document into individual sentences, embeds every sentence via the
   active `EmbeddingProvider`, and computes cosine distance `(1 - cos_sim)`
   between consecutive sentences. Whenever distance exceeds the 80th percentile
   (a sharp topic shift!), a chunk boundary is placed!

4. PARENT-CHILD / HIERARCHICAL SMALL-TO-BIG (`ChunkingStrategy.PARENT_CHILD`):
   Resolves the core embedding-vs-LLM size dilemma:
   - Step A: Build large `ParentChunk` blocks (~1400 tokens) preserving broad
             surrounding narrative and caveats.
   - Step B: Subdivide each parent into small, focused `ChildChunk` blocks
             (~350 tokens) carrying `parent_id`.
   - Step C: Embed & BM25-index ONLY the crisp child chunks for high precision;
             at retrieval time expand matched children back to their parents!

5. CONTEXTUAL RETRIEVAL ENRICHMENT (Anthropic 2024):
   Prepends `[Document: <name> | Section: <title> | Page: <num>]` (and a brief
   document context summary) to every child chunk's `enriched_text` BEFORE
   embedding & BM25 indexing. Prevents isolated chunks like "Latency dropped by
   40%" from losing awareness of what document/system they describe!
===============================================================================
"""

from __future__ import annotations

import re
import uuid

import numpy as np

from app.core.tokens import count_tokens, split_by_token_window
from app.models.schemas import (
    ChildChunk,
    ChunkingStrategy,
    ParentChunk,
    ParsedPage,
)
from app.providers.base import EmbeddingProvider

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

# Priority order of separators for Recursive Structure-Aware Splitting
_RECURSIVE_SEPARATORS = [
    "\n## ",
    "\n### ",
    "\n\n",
    "\n",
    ". ",
    " ",
]


def build_contextual_header(
    document_name: str,
    section_title: str,
    page_number: int,
    doc_context: str = "",
) -> str:
    """
    Construct the Anthropic-style Contextual Retrieval prefix prepended to each
    chunk prior to embedding and BM25 indexing.
    """
    header = (
        f"[Document: {document_name} | Section: {section_title} | Page: {page_number}]"
    )
    if doc_context:
        header = f"{header}\n[Context: {doc_context}]"
    return header


def _recursive_split_pieces(text: str, max_tokens: int, sep_idx: int = 0) -> list[str]:
    """Recursively break text until every piece fits within `max_tokens`."""
    stripped = text.strip()
    if not stripped:
        return []
    if count_tokens(stripped) <= max_tokens:
        return [stripped]
    if sep_idx >= len(_RECURSIVE_SEPARATORS):
        return split_by_token_window(stripped, chunk_size=max_tokens, chunk_overlap=0)

    sep = _RECURSIVE_SEPARATORS[sep_idx]
    if sep not in stripped:
        return _recursive_split_pieces(stripped, max_tokens, sep_idx + 1)

    parts = stripped.split(sep)
    rebuilt_parts: list[str] = []
    for i, part in enumerate(parts):
        # Preserve heading/period markers cleanly
        if sep in ("\n## ", "\n### ") and i > 0:
            candidate = sep.lstrip("\n") + part
        elif sep == ". " and i < len(parts) - 1:
            candidate = part + "."
        else:
            candidate = part
        candidate = candidate.strip()
        if candidate:
            rebuilt_parts.append(candidate)

    # If splitting produced only 1 piece, descend to finer separator
    if len(rebuilt_parts) <= 1:
        return _recursive_split_pieces(stripped, max_tokens, sep_idx + 1)

    out: list[str] = []
    for part in rebuilt_parts:
        if count_tokens(part) <= max_tokens:
            out.append(part)
        else:
            out.extend(_recursive_split_pieces(part, max_tokens, sep_idx + 1))
    return out


def _merge_pieces_with_overlap(
    pieces: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Pack atomic pieces into chunks <= `chunk_size` while preserving tail overlap."""
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for piece in pieces:
        p_tokens = count_tokens(piece)
        if current and current_tokens + p_tokens > chunk_size:
            chunks.append("\n\n".join(current).strip())

            # Carry trailing pieces whose combined size <= chunk_overlap
            overlap_pieces: list[str] = []
            overlap_tokens = 0
            for prev in reversed(current):
                prev_toks = count_tokens(prev)
                if overlap_tokens + prev_toks <= chunk_overlap:
                    overlap_pieces.insert(0, prev)
                    overlap_tokens += prev_toks
                else:
                    break
            current = overlap_pieces
            current_tokens = overlap_tokens

        current.append(piece)
        current_tokens += p_tokens

    if current:
        chunks.append("\n\n".join(current).strip())
    return [c for c in chunks if c]


def recursive_split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Structure-aware recursive chunking with token-bounded overlap."""
    pieces = _recursive_split_pieces(text, max_tokens=chunk_size)
    return _merge_pieces_with_overlap(pieces, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def _split_into_sentences(text: str) -> list[str]:
    """Split text into clean sentences for Semantic Chunking."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        parts = _SENTENCE_SPLIT_RE.split(para)
        for p in parts:
            cleaned = p.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


async def semantic_split_text(
    text: str,
    embedding_provider: EmbeddingProvider,
    max_chunk_tokens: int,
    breakpoint_percentile: float = 80.0,
) -> list[str]:
    """
    Semantic Chunking via Embedding Distance Breakpoints:
    1. Split text into sentences.
    2. Embed every sentence into L2-normalized vectors.
    3. Compute cosine distance `d_i = 1 - dot(v_i, v_{i+1})` between neighbors.
    4. Insert a topic boundary wherever `d_i >= percentile(distances, 80)`
       OR when the current chunk would exceed `max_chunk_tokens`.
    """
    sentences = _split_into_sentences(text)
    if len(sentences) <= 2:
        return recursive_split_text(text, chunk_size=max_chunk_tokens, chunk_overlap=40)

    vectors = await embedding_provider.embed_texts(sentences)
    arr = np.asarray(vectors, dtype=np.float32)

    # Cosine distance between adjacent sentences (vectors are L2-normalized)
    distances: list[float] = []
    for i in range(len(arr) - 1):
        sim = float(np.dot(arr[i], arr[i + 1]))
        distances.append(1.0 - max(-1.0, min(1.0, sim)))

    threshold = float(np.percentile(distances, breakpoint_percentile)) if distances else 1.0

    chunks: list[str] = []
    current_group: list[str] = [sentences[0]]
    current_tokens = count_tokens(sentences[0])

    for i, dist in enumerate(distances):
        next_sent = sentences[i + 1]
        next_tokens = count_tokens(next_sent)

        # Break on either a semantic topic shift OR hard token ceiling
        topic_shift = dist >= threshold and current_tokens >= max(60, max_chunk_tokens // 4)
        token_overflow = current_tokens + next_tokens > max_chunk_tokens

        if topic_shift or token_overflow:
            chunks.append(" ".join(current_group).strip())
            current_group = [next_sent]
            current_tokens = next_tokens
        else:
            current_group.append(next_sent)
            current_tokens += next_tokens

    if current_group:
        chunks.append(" ".join(current_group).strip())

    # Safety pass: split any single giant sentence that still exceeds max_chunk_tokens
    final_chunks: list[str] = []
    for ch in chunks:
        if count_tokens(ch) > max_chunk_tokens:
            final_chunks.extend(
                recursive_split_text(ch, chunk_size=max_chunk_tokens, chunk_overlap=30)
            )
        elif ch:
            final_chunks.append(ch)
    return final_chunks


async def chunk_document(
    *,
    doc_id: str,
    document_name: str,
    pages: list[ParsedPage],
    strategy: ChunkingStrategy,
    child_chunk_size: int,
    child_chunk_overlap: int,
    parent_chunk_size: int,
    parent_chunk_overlap: int,
    contextual_enrichment: bool,
    embedding_provider: EmbeddingProvider | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """
    Master chunking entry point producing `(parent_chunks, child_chunks)`.

    Note:
    - Under `PARENT_CHILD`, each large ParentChunk generates 1..M ChildChunks.
    - Under `RECURSIVE`, `SEMANTIC`, and `FIXED`, each chunk acts as both its
      own ParentChunk and ChildChunk (1:1 mapping), keeping downstream storage
      and retrieval APIs 100% uniform across all strategies!
    """
    # Build a brief document-level outline from the first few unique section titles
    unique_headings = list(dict.fromkeys(p.section_title for p in pages if p.section_title))
    doc_context = "Topics: " + ", ".join(unique_headings[:6]) if unique_headings else ""

    parent_chunks: list[ParentChunk] = []
    child_chunks: list[ChildChunk] = []
    parent_idx = 0
    child_idx = 0

    for page in pages:
        if strategy == ChunkingStrategy.PARENT_CHILD:
            # Stage 1: Build large structure-aware Parent blocks
            parent_texts = recursive_split_text(
                page.text,
                chunk_size=parent_chunk_size,
                chunk_overlap=parent_chunk_overlap,
            )
            for p_text in parent_texts:
                parent_id = f"{doc_id}_p{parent_idx}_{uuid.uuid4().hex[:6]}"
                parent_chunks.append(
                    ParentChunk(
                        parent_id=parent_id,
                        doc_id=doc_id,
                        document_name=document_name,
                        chunk_index=parent_idx,
                        page_number=page.page_number,
                        section_title=page.section_title,
                        text=p_text,
                        token_count=count_tokens(p_text),
                    )
                )
                parent_idx += 1

                # Stage 2: Subdivide each Parent into crisp Child chunks
                sub_texts = recursive_split_text(
                    p_text,
                    chunk_size=child_chunk_size,
                    chunk_overlap=child_chunk_overlap,
                )
                offset_cursor = 0
                for c_text in sub_texts:
                    pos = p_text.find(c_text[:40], offset_cursor)
                    char_start = pos if pos >= 0 else offset_cursor
                    char_end = char_start + len(c_text)
                    offset_cursor = max(offset_cursor, char_start)

                    header = build_contextual_header(
                        document_name, page.section_title, page.page_number, doc_context
                    )
                    enriched = f"{header}\n\n{c_text}" if contextual_enrichment else c_text

                    child_chunks.append(
                        ChildChunk(
                            chunk_id=f"{doc_id}_c{child_idx}_{uuid.uuid4().hex[:6]}",
                            parent_id=parent_id,
                            doc_id=doc_id,
                            document_name=document_name,
                            chunk_index=child_idx,
                            page_number=page.page_number,
                            section_title=page.section_title,
                            text=c_text,
                            enriched_text=enriched,
                            token_count=count_tokens(c_text),
                            char_start=char_start,
                            char_end=char_end,
                            metadata={"strategy": strategy.value},
                        )
                    )
                    child_idx += 1
        else:
            # Flat strategies: FIXED, RECURSIVE, or SEMANTIC (1:1 parent & child)
            if strategy == ChunkingStrategy.FIXED:
                flat_texts = split_by_token_window(
                    page.text,
                    chunk_size=child_chunk_size,
                    chunk_overlap=child_chunk_overlap,
                )
            elif strategy == ChunkingStrategy.SEMANTIC:
                if embedding_provider is None:
                    raise ValueError("Semantic chunking requires an EmbeddingProvider.")
                flat_texts = await semantic_split_text(
                    page.text,
                    embedding_provider=embedding_provider,
                    max_chunk_tokens=child_chunk_size,
                )
            else:  # ChunkingStrategy.RECURSIVE
                flat_texts = recursive_split_text(
                    page.text,
                    chunk_size=child_chunk_size,
                    chunk_overlap=child_chunk_overlap,
                )

            for txt in flat_texts:
                parent_id = f"{doc_id}_p{parent_idx}_{uuid.uuid4().hex[:6]}"
                tok_count = count_tokens(txt)
                parent_chunks.append(
                    ParentChunk(
                        parent_id=parent_id,
                        doc_id=doc_id,
                        document_name=document_name,
                        chunk_index=parent_idx,
                        page_number=page.page_number,
                        section_title=page.section_title,
                        text=txt,
                        token_count=tok_count,
                    )
                )
                parent_idx += 1

                header = build_contextual_header(
                    document_name, page.section_title, page.page_number, doc_context
                )
                enriched = f"{header}\n\n{txt}" if contextual_enrichment else txt

                child_chunks.append(
                    ChildChunk(
                        chunk_id=f"{doc_id}_c{child_idx}_{uuid.uuid4().hex[:6]}",
                        parent_id=parent_id,
                        doc_id=doc_id,
                        document_name=document_name,
                        chunk_index=child_idx,
                        page_number=page.page_number,
                        section_title=page.section_title,
                        text=txt,
                        enriched_text=enriched,
                        token_count=tok_count,
                        metadata={"strategy": strategy.value},
                    )
                )
                child_idx += 1

    return parent_chunks, child_chunks
