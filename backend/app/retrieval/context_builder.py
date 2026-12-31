"""
===============================================================================
POST-RETRIEVAL CONTEXT ENGINEERING (Parent Expansion, Compression, Reordering)
===============================================================================
RAG Learning Note:
Even after Hybrid Search + Cross-Encoder Reranking, HOW you assemble the final
context window passed to the LLM dramatically affects answer accuracy:

1. PARENT-CHILD (SMALL-TO-BIG) EXPANSION:
   We indexed small 350-token child chunks for sharp retrieval precision. Now
   we fetch each winning child's 1400-token `ParentChunk` from Neon PostgreSQL and
   deduplicate parents (if two child chunks came from the same parent, we keep
   the parent once while preserving the best child snippet for citations!).

2. CONTEXTUAL COMPRESSION (Extractive Sentence Pruning):
   Optional noise-reduction step that keeps only sentences inside a chunk
   sharing meaningful keyword/topic overlap with the user query, saving tokens
   and reducing distraction on dense pages.

3. LOST-IN-THE-MIDDLE REORDERING (Liu et al., 2023):
   Research proved LLMs exhibit a U-shaped attention curve: accuracy is highest
   for passages at the VERY START and VERY END of the prompt, and worst in the
   middle! So we interleave ranked passages:
       Input rank order : [1, 2, 3, 4, 5]
       Reordered order  : [1, 3, 5, 4, 2]
   Now #1 sits at the very top and #2 sits at the very bottom!

4. STRICT TOKEN BUDGETING:
   Guarantees the assembled context NEVER exceeds `max_context_tokens`.
===============================================================================
"""

from __future__ import annotations

import re

from app.core.tokens import count_tokens, truncate_to_tokens
from app.models.schemas import RetrievedChunk
from app.storage.relational_base import RelationalStore

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")


def reorder_lost_in_the_middle(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """
    Place highest-ranked chunks at the outer edges (start & end) of the prompt
    to counteract transformer "Lost in the Middle" attention decay.

    Example:
        [c1, c2, c3, c4, c5] -> [c1, c3, c5, c4, c2]
    """
    if len(chunks) <= 2:
        return list(chunks)
    left: list[RetrievedChunk] = []
    right: list[RetrievedChunk] = []
    for i, chunk in enumerate(chunks):
        if i % 2 == 0:
            left.append(chunk)
        else:
            right.insert(0, chunk)
    return left + right


def compress_chunk_text(query: str, text: str, max_sentences: int = 6) -> str:
    """
    Extractive Contextual Compression:
    Select the sentences most relevant to `query` while preserving original
    sentence order so grammatical coherence stays intact.
    """
    sentences = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
    if len(sentences) <= max_sentences:
        return text

    q_words = set(_WORD_RE.findall(query.lower()))
    if not q_words:
        return text

    scored = []
    for idx, sent in enumerate(sentences):
        s_words = set(_WORD_RE.findall(sent.lower()))
        overlap = len(q_words & s_words) / max(1, len(q_words))
        # Slightly favor lead sentence (often topic sentence)
        bonus = 0.08 if idx == 0 else 0.0
        scored.append((idx, overlap + bonus, sent))

    top = sorted(scored, key=lambda item: item[1], reverse=True)[:max_sentences]
    # Restore original chronological reading order
    top.sort(key=lambda item: item[0])
    return " ".join(item[2] for item in top)


class ContextBuilder:
    """Transforms reranked child chunks into an optimal, token-budgeted LLM context."""

    def __init__(self, db_store: RelationalStore) -> None:
        self._db = db_store

    async def build(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        enable_parent_expansion: bool = True,
        enable_compression: bool = False,
        enable_lost_in_middle: bool = True,
        min_relevance_score: float = 0.05,
        max_context_tokens: int = 6000,
    ) -> tuple[list[RetrievedChunk], str, dict[str, int | bool]]:
        """
        Execute Parent Expansion -> Thresholding -> Compression -> Reordering ->
        Token Budgeting, returning `(final_chunks, formatted_context_prompt, stats)`.
        """
        if not chunks:
            return [], "", {"expanded_parents": 0, "context_tokens": 0, "reordered": False}

        # 1. Soft threshold filter (always preserve top-1 chunk if everything is borderline)
        filtered = [c for c in chunks if c.final_score >= min_relevance_score]
        if not filtered:
            filtered = chunks[:1]

        # 2. Parent-Child (Small-to-Big) Expansion with parent deduplication
        expanded: list[RetrievedChunk] = []
        parents_expanded = 0

        if enable_parent_expansion:
            # Skip DB parent lookups for live web & MCP results (they carry full content directly)
            parent_ids = [
                c.parent_id for c in filtered if c.source_type not in ("web", "mcp")
            ]
            parent_map = (
                await self._db.get_parent_chunks_by_ids(parent_ids)
                if parent_ids
                else {}
            )
            seen_parents: set[str] = set()

            for chunk in filtered:
                if chunk.parent_id in seen_parents:
                    continue
                seen_parents.add(chunk.parent_id)
                copy = chunk.model_copy()
                if chunk.source_type in ("web", "mcp"):
                    copy.context_text = chunk.context_text or chunk.text
                else:
                    parent = parent_map.get(chunk.parent_id)
                    if parent is not None:
                        copy.context_text = parent.text
                        if len(parent.text) > len(chunk.text):
                            parents_expanded += 1
                    else:
                        copy.context_text = chunk.text
                expanded.append(copy)
        else:
            expanded = []
            for chunk in filtered:
                copy = chunk.model_copy()
                if not copy.context_text:
                    copy.context_text = copy.text
                expanded.append(copy)

        # 3. Optional Extractive Contextual Compression
        if enable_compression:
            for chunk in expanded:
                chunk.context_text = compress_chunk_text(query, chunk.context_text)

        # 4. Lost-in-the-Middle Reordering
        if enable_lost_in_middle and len(expanded) > 2:
            ordered = reorder_lost_in_the_middle(expanded)
            reordered = True
        else:
            ordered = expanded
            reordered = False

        # 5. Strict Token Budget Packing & Source Block Formatting
        budgeted_chunks: list[RetrievedChunk] = []
        formatted_blocks: list[str] = []
        used_tokens = 0

        for idx, chunk in enumerate(ordered, start=1):
            if chunk.source_type == "web":
                header = (
                    f"[SOURCE {idx} | Web: {chunk.document_name} | "
                    f"Title: {chunk.section_title} | URL: {chunk.source_url or 'N/A'}]"
                )
            elif chunk.source_type == "mcp":
                header = (
                    f"[SOURCE {idx} | MCP ({chunk.document_name}): "
                    f"{chunk.section_title} | URL: {chunk.source_url or 'N/A'}]"
                )
            else:
                header = (
                    f"[SOURCE {idx} | Document: {chunk.document_name} | "
                    f"Section: {chunk.section_title} | Page: {chunk.page_number}]"
                )
            block_text = f"{header}\n{chunk.context_text}"
            block_tokens = count_tokens(block_text)

            if used_tokens + block_tokens > max_context_tokens:
                remaining = max_context_tokens - used_tokens - count_tokens(header) - 20
                if remaining >= 120 and not budgeted_chunks:
                    truncated = truncate_to_tokens(chunk.context_text, remaining)
                    copy = chunk.model_copy()
                    copy.context_text = truncated
                    budgeted_chunks.append(copy)
                    formatted_blocks.append(f"{header}\n{truncated}")
                    used_tokens += count_tokens(f"{header}\n{truncated}")
                break

            budgeted_chunks.append(chunk)
            formatted_blocks.append(block_text)
            used_tokens += block_tokens

        formatted_context = "\n\n---\n\n".join(formatted_blocks)
        stats = {
            "expanded_parents": parents_expanded,
            "final_chunks": len(budgeted_chunks),
            "context_tokens": used_tokens,
            "reordered": reordered,
            "compressed": enable_compression,
        }
        return budgeted_chunks, formatted_context, stats
