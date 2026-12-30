"""Tests for Hybrid Search (Dense + BM25 + RRF), Rerankers, MMR, Parent Expansion & Lost-in-the-Middle."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.api.deps import ServiceContainer
from app.models.schemas import RerankerBackend, RetrievalConfig, RetrievalMode, RetrievedChunk
from app.retrieval.context_builder import compress_chunk_text, reorder_lost_in_the_middle
from app.retrieval.hybrid_search import fuse_with_rrf
from app.retrieval.reranker import apply_mmr


def test_rrf_consensus_beats_single_modality_outlier() -> None:
    """A document ranked #2 in BOTH Dense and BM25 should beat a #1 in only one list."""
    dense_hits = [
        {"payload": {"chunk_id": "a", "parent_id": "pa", "doc_id": "d1", "document_name": "f", "page_number": 1, "section_title": "S", "text": "only dense"}, "score": 0.95, "rank": 1},
        {"payload": {"chunk_id": "b", "parent_id": "pb", "doc_id": "d1", "document_name": "f", "page_number": 2, "section_title": "S", "text": "both consensus"}, "score": 0.88, "rank": 2},
    ]
    bm25_hits = [
        {"payload": {"chunk_id": "c", "parent_id": "pc", "doc_id": "d1", "document_name": "f", "page_number": 3, "section_title": "S", "text": "only bm25"}, "score": 12.0, "rank": 1},
        {"payload": {"chunk_id": "b", "parent_id": "pb", "doc_id": "d1", "document_name": "f", "page_number": 2, "section_title": "S", "text": "both consensus"}, "score": 10.5, "rank": 2},
    ]
    fused = fuse_with_rrf([("dense", 0.6, dense_hits), ("bm25", 0.4, bm25_hits)], rrf_k=60, top_k=5)
    assert fused[0].chunk_id == "b"
    assert set(fused[0].retrieval_methods) == {"dense", "bm25"}


def test_lost_in_the_middle_reordering() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id=f"c{i}", parent_id=f"p{i}", doc_id="d", document_name="f",
            page_number=i, section_title="s", text=f"t{i}", context_text=f"t{i}",
            final_score=1.0 - i * 0.1,
        )
        for i in range(1, 6)
    ]
    reordered = reorder_lost_in_the_middle(chunks)
    assert [c.chunk_id for c in reordered] == ["c1", "c3", "c5", "c4", "c2"]


def test_mmr_promotes_diversity_over_near_duplicate() -> None:
    chunks = [
        RetrievedChunk(chunk_id="c1", parent_id="p1", doc_id="d", document_name="f", page_number=1, section_title="s", text="reciprocal rank fusion combines dense vectors and sparse bm25 scores", context_text="", final_score=0.95),
        RetrievedChunk(chunk_id="c2", parent_id="p2", doc_id="d", document_name="f", page_number=1, section_title="s", text="reciprocal rank fusion combines dense vectors and sparse bm25 scores smoothly", context_text="", final_score=0.92),
        RetrievedChunk(chunk_id="c3", parent_id="p3", doc_id="d", document_name="f", page_number=2, section_title="s", text="cross encoder reranking uses transformer attention to improve precision", context_text="", final_score=0.86),
    ]
    picked = apply_mmr(chunks, top_k=2, lambda_mult=0.6)
    assert [c.chunk_id for c in picked] == ["c1", "c3"]


def test_contextual_compression_keeps_relevant_sentences() -> None:
    text = (
        "Introductory overview of modern architectures. "
        "Unrelated weather note about rain in Seattle. "
        "Another filler sentence about coffee shops. "
        "Reciprocal Rank Fusion uses smoothing constant k=60 across modalities. "
        "More filler text about mountain hiking trails. "
        "Yet another unrelated paragraph about bicycles. "
        "Hybrid search merges dense embeddings with BM25 lexical matches."
    )
    compressed = compress_chunk_text("What constant k does Reciprocal Rank Fusion use?", text, max_sentences=3)
    assert "k=60" in compressed
    assert len(compressed) < len(text)


@pytest.mark.asyncio
async def test_hybrid_vs_dense_vs_sparse_and_parent_expansion(
    container: ServiceContainer,
    sample_docs_dir: Path,
) -> None:
    await container.ingestion.ingest_file_path(sample_docs_dir / "production_rag_handbook.md")

    for mode in (RetrievalMode.HYBRID, RetrievalMode.DENSE, RetrievalMode.SPARSE):
        cfg = RetrievalConfig(retrieval_mode=mode, reranker_backend=RerankerBackend.LEXICAL)
        fused, diag = await container.hybrid_retriever.retrieve(
            queries=["Reciprocal Rank Fusion BM25 k=60"],
            config=cfg,
        )
        assert len(fused) >= 1
        assert diag["mode"] == mode.value

    # Full rerank + context build
    cfg = RetrievalConfig(retrieval_mode=RetrievalMode.HYBRID, reranker_backend=RerankerBackend.LEXICAL)
    fused, _ = await container.hybrid_retriever.retrieve(queries=["Parent-Child chunking 1400 tokens"], config=cfg)
    reranked, r_diag = await container.reranker.rerank(
        query="Parent-Child chunking 1400 tokens",
        chunks=fused,
        backend=RerankerBackend.LEXICAL,
        top_k=4,
        enable_mmr=True,
    )
    assert r_diag["selected_out"] >= 1
    final_chunks, formatted, stats = await container.context_builder.build(
        query="Parent-Child chunking 1400 tokens",
        chunks=reranked,
        enable_parent_expansion=True,
        enable_lost_in_middle=True,
    )
    assert len(final_chunks) >= 1
    assert "[SOURCE 1" in formatted
    assert stats["context_tokens"] > 0
