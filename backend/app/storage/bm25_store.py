"""
===============================================================================
PERSISTENT BM25 SPARSE LEXICAL SEARCH STORE
===============================================================================
RAG Learning Note:
Why do we need BM25 alongside Dense Vector Search?
Dense vectors map *meaning* smoothly, which makes them great at paraphrasing —
but surprisingly weak on exact identifiers:
- Error codes (`ERR_QDRANT_409`)
- Acronyms (`RRF`, `CRAG`, `HyDE`, `MMR`, `SLA`)
- Specific section numbers (`Section 230(c)(1)`, `2.3`)
- Product names, SKUs, or rare proper nouns

BM25 (Best Matching 25 — Robertson & Zaragoza, 2009) scores each chunk `D`
against query terms `q_1..q_n`:

    BM25(D, Q) = sum_i IDF(q_i) * [ f(q_i, D) * (k1 + 1) ]
                                / [ f(q_i, D) + k1 * (1 - b + b * |D|/avgdl) ]

Where:
- `IDF(q_i)` rewards rare, discriminative keywords over common words.
- `k1` (~1.5) creates diminishing returns for term repetition (TF saturation).
- `b`  (~0.75) penalizes overly verbose chunks normalized by average doc length.

We persist the corpus to JSON on disk so BM25 survives server restarts!
===============================================================================
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.models.schemas import ChildChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")

# Minimal stopword set — intentionally preserves technical words & negations
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "this", "to", "was", "were", "will", "with",
    }
)


def bm25_tokenize(text: str) -> list[str]:
    """
    Domain-aware lexical tokenizer for BM25:
    - Lowercases text
    - Preserves compound technical identifiers (e.g. `err_qdrant_409`, `2.3`)
      AND emits their sub-tokens so both exact and partial matches hit!
    - Filters ultra-common English glue words
    """
    raw_tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS or len(tok) <= 1:
            continue
        out.append(tok)
        # Also emit split components of compound tokens (e.g. `parent-child` -> `parent`, `child`)
        if any(sep in tok for sep in ("_", "-", ".")):
            for part in re.split(r"[._\-]+", tok):
                if part and len(part) > 1 and part not in _STOPWORDS:
                    out.append(part)
    return out


class BM25Store:
    """Thread-safe, disk-persisted BM25Okapi sparse retrieval index."""

    def __init__(self, index_path: Path) -> None:
        self._index_path = index_path
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        self._lock = asyncio.Lock()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self._index_path.exists():
            return
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._records = data
                self._rebuild_index()
        except Exception:
            self._records = []
            self._bm25 = None

    def _save_to_disk(self) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._records, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._index_path)

    def _rebuild_index(self) -> None:
        if not self._records:
            self._tokenized_corpus = []
            self._bm25 = None
            return
        self._tokenized_corpus = [
            bm25_tokenize(rec["enriched_text"]) for rec in self._records
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    async def add_chunks(self, chunks: list[ChildChunk]) -> None:
        """Add child chunks to the BM25 index and persist to disk."""
        if not chunks:
            return
        async with self._lock:
            existing_ids = {r["chunk_id"] for r in self._records}
            for c in chunks:
                if c.chunk_id in existing_ids:
                    continue
                self._records.append(
                    {
                        "chunk_id": c.chunk_id,
                        "parent_id": c.parent_id,
                        "doc_id": c.doc_id,
                        "document_name": c.document_name,
                        "chunk_index": c.chunk_index,
                        "page_number": c.page_number,
                        "section_title": c.section_title,
                        "text": c.text,
                        "enriched_text": c.enriched_text,
                        "token_count": c.token_count,
                    }
                )
            self._rebuild_index()
            await asyncio.to_thread(self._save_to_disk)

    async def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all chunks for `doc_id`, rebuild BM25 stats, and persist."""
        async with self._lock:
            before = len(self._records)
            self._records = [r for r in self._records if r["doc_id"] != doc_id]
            if len(self._records) != before:
                self._rebuild_index()
                await asyncio.to_thread(self._save_to_disk)

    async def search(
        self,
        query: str,
        top_k: int = 15,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Score all indexed chunks with BM25Okapi and return the top-K non-zero hits.
        Optionally filters results by `doc_ids`.
        """
        async with self._lock:
            if self._bm25 is None or not self._records:
                return []

            query_tokens = bm25_tokenize(query)
            if not query_tokens:
                return []

            scores = self._bm25.get_scores(query_tokens)
            allowed = set(doc_ids) if doc_ids else None

            scored_indices: list[tuple[int, float]] = []
            for idx, score in enumerate(scores):
                if score <= 0.0:
                    continue
                if allowed is not None and self._records[idx]["doc_id"] not in allowed:
                    continue
                scored_indices.append((idx, float(score)))

            scored_indices.sort(key=lambda pair: pair[1], reverse=True)

            results: list[dict[str, Any]] = []
            for rank, (idx, score) in enumerate(scored_indices[:top_k], start=1):
                results.append(
                    {
                        "payload": dict(self._records[idx]),
                        "score": score,
                        "rank": rank,
                    }
                )
            return results

    @property
    def chunk_count(self) -> int:
        return len(self._records)
