"""
===============================================================================
POST-RETRIEVAL RERANKING (Cross-Encoder / LLM / Lexical) + MMR DIVERSIFICATION
===============================================================================
RAG Learning Note:
Why is a 2-Stage Retrieval Architecture (Retrieve -> Rerank) the gold standard
in production RAG?

Stage 1 (Bi-Encoder Dense + BM25):
- Encodes queries and chunks *separately* so search takes milliseconds across
  millions of chunks. Great RECALL, weaker fine-grained PRECISION.

Stage 2 (Cross-Encoder Reranker):
- Concatenates `[CLS] query [SEP] chunk_text [SEP]` and runs full transformer
  cross-attention between EVERY query token and EVERY chunk token!
- Too slow for 1,000,000 chunks, but blazingly fast (~30-80ms on CPU via
  FlashRank ONNX `ms-marco-MiniLM-L-12-v2`) over the top 15–20 fused candidates!
- Dramatically promotes the truly exact-answer chunk from rank #9 up to rank #1.

Stage 2b (MMR — Maximal Marginal Relevance, Carbonell & Goldstein 1998):
- Even after reranking, chunks #1, #2, and #3 might be overlapping slices of
  the exact same paragraph! MMR iteratively picks the chunk maximizing:
      MMR(c) = lambda * relevance(c) - (1 - lambda) * max_{s in picked} sim(c, s)
  giving the LLM both high relevance AND broad coverage across distinct facts!
===============================================================================
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from app.core.logging import get_logger
from app.models.schemas import RerankerBackend, RetrievedChunk
from app.providers.base import LLMProvider

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _token_set(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def apply_mmr(
    chunks: list[RetrievedChunk],
    *,
    top_k: int,
    lambda_mult: float = 0.7,
) -> list[RetrievedChunk]:
    """
    Maximal Marginal Relevance (MMR) diversification.
    Balances relevance (`lambda_mult`) against redundancy (`1 - lambda_mult`)
    relative to chunks already selected into the final set.
    """
    if len(chunks) <= 1 or top_k <= 0:
        return chunks[:top_k]

    token_sets = [_token_set(c.text) for c in chunks]
    selected_indices: list[int] = [0]  # Always keep the #1 highest-scoring chunk
    remaining = list(range(1, len(chunks)))

    while remaining and len(selected_indices) < top_k:
        best_idx = remaining[0]
        best_mmr = float("-inf")

        for idx in remaining:
            relevance = chunks[idx].final_score
            max_redundancy = max(
                _jaccard_similarity(token_sets[idx], token_sets[s])
                for s in selected_indices
            )
            mmr_score = lambda_mult * relevance - (1.0 - lambda_mult) * max_redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    return [chunks[i] for i in selected_indices]


class RerankerService:
    """
    Multi-backend reranker supporting:
    - `FLASHRANK` : Local ONNX Cross-Encoder (`ms-marco-MiniLM-L-12-v2`)
    - `LLM`       : LLM-as-Reranker
    - `LEXICAL`   : Fast deterministic query-coverage + phrase-proximity scorer
    - `NONE`      : Bypass reranking (pass RRF order straight through)
    """

    def __init__(self, llm: LLMProvider, cache_dir: str | None = None) -> None:
        self._llm = llm
        self._cache_dir = cache_dir
        self._flashrank_ranker: Any | None = None
        self._flashrank_failed = False

    def _get_flashrank(self) -> Any | None:
        """Lazy-load FlashRank ONNX cross-encoder once (falls back gracefully if offline)."""
        if self._flashrank_ranker is not None:
            return self._flashrank_ranker
        if self._flashrank_failed:
            return None
        try:
            from flashrank import Ranker

            kwargs: dict[str, Any] = {"model_name": "ms-marco-MiniLM-L-12-v2"}
            if self._cache_dir:
                kwargs["cache_dir"] = self._cache_dir
            self._flashrank_ranker = Ranker(**kwargs)
            logger.info("flashrank_loaded", model="ms-marco-MiniLM-L-12-v2")
            return self._flashrank_ranker
        except Exception as exc:
            self._flashrank_failed = True
            logger.warning(
                "flashrank_unavailable_falling_back_to_lexical",
                error=str(exc),
            )
            return None

    def _rerank_flashrank_sync(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk] | None:
        ranker = self._get_flashrank()
        if ranker is None:
            return None
        from flashrank import RerankRequest

        passages = [
            {
                "id": i,
                "text": f"{c.section_title}: {c.text}",
                "meta": {"chunk_id": c.chunk_id},
            }
            for i, c in enumerate(chunks)
        ]
        results = ranker.rerank(RerankRequest(query=query, passages=passages))
        reranked: list[RetrievedChunk] = []
        for item in results:
            chunk = chunks[int(item["id"])].model_copy()
            score = float(item["score"])
            chunk.rerank_score = round(score, 4)
            # Blend strong cross-encoder score (85%) with RRF prior (15%) for stability
            chunk.final_score = round(0.85 * score + 0.15 * chunk.final_score, 4)
            reranked.append(chunk)
        reranked.sort(key=lambda c: c.final_score, reverse=True)
        return reranked

    def _rerank_lexical(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """
        Deterministic cross-feature lexical reranker (zero downloads, <1ms):
        Combines query term coverage, heading match bonus, exact bigram hits,
        and prior normalized RRF score.
        """
        q_tokens = _token_set(query)
        q_words = _WORD_RE.findall(query.lower())
        q_bigrams = {
            f"{q_words[i]} {q_words[i + 1]}" for i in range(len(q_words) - 1)
        }

        reranked: list[RetrievedChunk] = []
        for chunk in chunks:
            copy = chunk.model_copy()
            body_lower = f"{chunk.section_title} {chunk.text}".lower()
            c_tokens = _token_set(body_lower)
            heading_tokens = _token_set(chunk.section_title)

            coverage = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            heading_hit = len(q_tokens & heading_tokens) / max(1, len(q_tokens))
            bigram_hit = (
                sum(1 for bg in q_bigrams if bg in body_lower) / max(1, len(q_bigrams))
                if q_bigrams
                else 0.0
            )
            lex_score = min(
                1.0,
                0.55 * coverage + 0.25 * bigram_hit + 0.20 * heading_hit,
            )
            copy.rerank_score = round(lex_score, 4)
            copy.final_score = round(0.65 * lex_score + 0.35 * chunk.final_score, 4)
            reranked.append(copy)

        reranked.sort(key=lambda c: c.final_score, reverse=True)
        return reranked

    async def _rerank_llm(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Score candidate passages directly using the configured LLM."""
        numbered = "\n".join(
            f"[{i}] ({c.document_name} | {c.section_title}): {c.text[:350]}"
            for i, c in enumerate(chunks)
        )
        prompt = (
            "Rate each passage's relevance to the user query on a scale from 0.0 "
            "(irrelevant) to 1.0 (directly answers the query).\n\n"
            f"Query: {query}\n\n"
            f"Passages:\n{numbered}\n\n"
            'Return JSON strictly as: {"rankings": [{"index": 0, "score": 0.92}, ...]}'
        )
        data, _ = await self._llm.generate_json(
            prompt, temperature=0.0, max_tokens=600, fallback={"rankings": []}
        )
        score_map: dict[int, float] = {}
        for item in data.get("rankings", []):
            if isinstance(item, dict) and "index" in item and "score" in item:
                try:
                    score_map[int(item["index"])] = max(
                        0.0, min(1.0, float(item["score"]))
                    )
                except (TypeError, ValueError):
                    continue

        if not score_map:
            return self._rerank_lexical(query, chunks)

        reranked: list[RetrievedChunk] = []
        for i, chunk in enumerate(chunks):
            copy = chunk.model_copy()
            s = score_map.get(i, chunk.final_score * 0.5)
            copy.rerank_score = round(s, 4)
            copy.final_score = round(0.8 * s + 0.2 * chunk.final_score, 4)
            reranked.append(copy)
        reranked.sort(key=lambda c: c.final_score, reverse=True)
        return reranked

    async def rerank(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        backend: RerankerBackend,
        top_k: int,
        enable_mmr: bool = True,
        mmr_lambda: float = 0.7,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Run selected reranker backend followed by optional MMR diversification."""
        if not chunks:
            return [], {"backend_used": backend.value, "mmr_applied": False}

        used_backend = backend.value
        if backend == RerankerBackend.NONE:
            scored = list(chunks)
        elif backend == RerankerBackend.FLASHRANK:
            res = await asyncio.to_thread(self._rerank_flashrank_sync, query, chunks)
            if res is not None:
                scored = res
            else:
                used_backend = "lexical (flashrank fallback)"
                scored = self._rerank_lexical(query, chunks)
        elif backend == RerankerBackend.LLM:
            scored = await self._rerank_llm(query, chunks)
        else:  # RerankerBackend.LEXICAL
            scored = self._rerank_lexical(query, chunks)

        if enable_mmr and len(scored) > top_k:
            final_chunks = apply_mmr(scored, top_k=top_k, lambda_mult=mmr_lambda)
            mmr_applied = True
        else:
            final_chunks = scored[:top_k]
            mmr_applied = False

        return final_chunks, {
            "backend_used": used_backend,
            "candidates_in": len(chunks),
            "selected_out": len(final_chunks),
            "mmr_applied": mmr_applied,
            "top_score": final_chunks[0].final_score if final_chunks else 0.0,
        }
