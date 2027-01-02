"""Tests for Long-Document Summarization (Map-Reduce, Refine, Query-Focused) & RAGAS Evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.api.deps import ServiceContainer
from app.evaluation.evaluator import compute_ir_metrics
from app.models.schemas import RerankerBackend, RetrievalConfig, SummarizationMode


def test_ir_metrics_math() -> None:
    chunks = [
        "Irrelevant paragraph about gardening.",
        "Reciprocal Rank Fusion merges dense and bm25 using k=60.",
    ]
    recall, mrr, ndcg, precision = compute_ir_metrics(
        chunks, ["reciprocal", "bm25", "60"]
    )
    assert recall == 1.0
    assert mrr == 0.5  # First relevant chunk is at rank 2 -> 1/2 = 0.5
    assert 0.5 < ndcg < 1.0
    assert precision == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        SummarizationMode.MAP_REDUCE,
        SummarizationMode.REFINE,
        SummarizationMode.QUERY_FOCUSED,
        SummarizationMode.STUDY_ROADMAP,
    ],
)
async def test_all_summarization_modes(
    container: ServiceContainer,
    sample_docs_dir: Path,
    mode: SummarizationMode,
) -> None:
    ing = await container.ingestion.ingest_file_path(
        sample_docs_dir / "long_document_summarization_guide.md"
    )
    res = await container.summarizer.summarize(
        doc_id=ing.document.doc_id,
        mode=mode,
        focus_query="latency and citation accuracy benchmarks"
        if mode == SummarizationMode.QUERY_FOCUSED
        else None,
    )
    assert res.mode == mode
    assert res.executive_summary
    assert len(res.section_summaries) >= 1
    if mode == SummarizationMode.STUDY_ROADMAP:
        assert "# Study Roadmap:" in res.markdown_report
        assert res.mermaid_diagram
        assert "```mermaid" in res.markdown_report
    else:
        assert "# Summary:" in res.markdown_report
    assert res.total_tokens_processed > 0


@pytest.mark.asyncio
async def test_query_focused_auto_upgrades_to_study_roadmap(
    container: ServiceContainer,
    sample_docs_dir: Path,
) -> None:
    ing = await container.ingestion.ingest_file_path(
        sample_docs_dir / "long_document_summarization_guide.md"
    )
    res = await container.summarizer.summarize(
        doc_id=ing.document.doc_id,
        mode=SummarizationMode.QUERY_FOCUSED,
        focus_query="Create a structured roadmap so we can study one topic at a time and skip about the authors",
    )
    assert res.mode == SummarizationMode.STUDY_ROADMAP
    assert res.mermaid_diagram
    assert len(res.section_summaries) >= 1


@pytest.mark.asyncio
async def test_ragas_evaluator_end_to_end(
    container: ServiceContainer,
    sample_docs_dir: Path,
) -> None:
    await container.ingestion.ingest_file_path(sample_docs_dir / "production_rag_handbook.md")
    await container.ingestion.ingest_file_path(sample_docs_dir / "long_document_summarization_guide.md")

    report = await container.evaluator.evaluate(
        config=RetrievalConfig(reranker_backend=RerankerBackend.LEXICAL)
    )
    assert report.sample_count == 4
    assert report.avg_recall_at_k > 0.5
    assert report.avg_mrr > 0.5
    assert report.avg_faithfulness > 0.7
    assert report.avg_answer_relevance > 0.7
