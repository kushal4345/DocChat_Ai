"""
===============================================================================
LONG-DOCUMENT SUMMARIZATION ENGINE (Map-Reduce, Iterative Refine, Query-Focused)
===============================================================================
RAG Learning Note:
Why can't you just dump a 150-page PDF into a single LLM prompt ("Stuff")?
1. Context overflow on very long documents.
2. Attention dilution ("Context Rot") where middle sections get skipped.
3. Missing granular page/section citations.

This engine implements ALL THREE production long-document summarization patterns:

1. MAP-REDUCE (Hierarchical, Parallel):
   - Packs ordered `ParentChunk` blocks into token-budgeted batches (~2,200 tokens),
     preserving exact `page_range` (e.g. `p. 4-6`) and section titles.
   - MAP phase: Summarizes batches concurrently (bounded semaphore = 4) into
     structured `(summary, key_points)` with page citations.
   - HIERARCHICAL REDUCE phase: If partial summaries exceed the reduce token
     budget, reduces them recursively in tree layers until they fit cleanly,
     producing a cohesive Executive Summary + Key Takeaways + Section Breakdown!

2. ITERATIVE REFINE (Sequential Rolling Draft):
   - Walks sections in reading order, updating a rolling draft summary:
     `draft_{i} = refine(draft_{i-1}, section_i)`
   - Best when later chapters amend earlier definitions (legal contracts, specs).

3. QUERY-FOCUSED SUMMARIZATION:
   - Uses `HybridRetriever` scoped to `doc_id` to select only passages relevant
     to `focus_query`, then synthesizes a targeted summary with citations!
===============================================================================
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from app.core.logging import get_logger, measure_ms
from app.core.tokens import count_tokens
from app.models.schemas import (
    ParentChunk,
    RetrievalConfig,
    SectionSummary,
    SummarizationMode,
    SummarizeResponse,
)
from app.providers.base import LLMProvider
from app.retrieval.hybrid_search import HybridRetriever
from app.storage.sqlite_store import SQLiteStore

logger = get_logger(__name__)

_MAP_BATCH_MAX_TOKENS = 2200
_REDUCE_MAX_TOKENS = 4200
_MAX_CONCURRENCY = 4


@dataclass
class _SummaryBatch:
    """A token-budgeted group of contiguous sections ready for summarization."""

    section_title: str
    page_start: int
    page_end: int
    text: str
    token_count: int

    @property
    def page_range(self) -> str:
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"p. {self.page_start}-{self.page_end}"


def _group_into_batches(
    chunks: list[ParentChunk], max_tokens: int = _MAP_BATCH_MAX_TOKENS
) -> list[_SummaryBatch]:
    """Pack ordered ParentChunks into token-bounded batches without exceeding budget."""
    batches: list[_SummaryBatch] = []
    buf_texts: list[str] = []
    buf_titles: list[str] = []
    buf_tokens = 0
    page_start: int | None = None
    page_end: int = 1

    for ch in chunks:
        formatted = f"### {ch.section_title} (p. {ch.page_number})\n{ch.text}"
        toks = count_tokens(formatted)

        if buf_texts and buf_tokens + toks > max_tokens:
            title = " / ".join(dict.fromkeys(buf_titles))[:90]
            batches.append(
                _SummaryBatch(
                    section_title=title,
                    page_start=page_start or 1,
                    page_end=page_end,
                    text="\n\n".join(buf_texts),
                    token_count=buf_tokens,
                )
            )
            buf_texts = []
            buf_titles = []
            buf_tokens = 0
            page_start = None

        if page_start is None:
            page_start = ch.page_number
        page_end = max(page_end, ch.page_number) if page_start != ch.page_number else ch.page_number
        buf_texts.append(formatted)
        buf_titles.append(ch.section_title)
        buf_tokens += toks

    if buf_texts:
        title = " / ".join(dict.fromkeys(buf_titles))[:90]
        batches.append(
            _SummaryBatch(
                section_title=title,
                page_start=page_start or 1,
                page_end=page_end,
                text="\n\n".join(buf_texts),
                token_count=buf_tokens,
            )
        )
    return batches


class SummarizationEngine:
    """Production long-document summarizer supporting Map-Reduce, Refine & Query-Focused."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        sqlite_store: SQLiteStore,
        hybrid_retriever: HybridRetriever,
    ) -> None:
        self._llm = llm
        self._sqlite = sqlite_store
        self._retriever = hybrid_retriever

    async def _map_single_batch(
        self,
        batch: _SummaryBatch,
        *,
        focus_query: str | None,
        semaphore: asyncio.Semaphore,
    ) -> SectionSummary:
        focus_line = (
            f"Focus strictly on aspects related to: {focus_query}\n"
            if focus_query
            else ""
        )
        prompt = (
            "You are an expert technical document analyst. Summarize the following "
            "document section accurately without inventing any facts. Preserve key "
            "numbers, metrics, definitions, and cite page numbers like (p. X).\n"
            f"{focus_line}\n"
            f"Section: {batch.section_title} ({batch.page_range})\n\n"
            f"Document Text:\n{batch.text}\n\n"
            "Return JSON strictly as:\n"
            '{"summary": "concise 2-4 sentence summary with page citations", '
            '"key_points": ["bullet 1 (p. X)", "bullet 2 (p. X)"]}'
        )
        async with semaphore:
            data, _ = await self._llm.generate_json(
                prompt,
                temperature=0.1,
                max_tokens=500,
                fallback={
                    "summary": batch.text[:350],
                    "key_points": [f"Covered {batch.section_title} ({batch.page_range})."],
                },
            )
        summary = str(data.get("summary") or batch.text[:350]).strip()
        raw_points = data.get("key_points") or []
        points = [str(p).strip() for p in raw_points if isinstance(p, str) and p.strip()]
        return SectionSummary(
            section_title=batch.section_title,
            page_range=batch.page_range,
            summary=summary,
            key_points=points[:5],
        )

    async def _hierarchical_reduce(
        self,
        section_summaries: list[SectionSummary],
        *,
        document_name: str,
        focus_query: str | None,
        max_words: int,
    ) -> tuple[str, list[str]]:
        """
        Recursively condense section summaries if they exceed `_REDUCE_MAX_TOKENS`,
        then synthesize the final Executive Summary and Key Takeaways.
        """
        # Convert section summaries into compact strings
        entries = [
            f"- [{s.section_title} | {s.page_range}]: {s.summary} "
            + ("Key points: " + "; ".join(s.key_points) if s.key_points else "")
            for s in section_summaries
        ]

        # Hierarchical tree collapse if document is massive (e.g., 100+ sections)
        while count_tokens("\n".join(entries)) > _REDUCE_MAX_TOKENS and len(entries) > 2:
            condensed: list[str] = []
            group_size = 5
            for i in range(0, len(entries), group_size):
                grp = "\n".join(entries[i : i + group_size])
                resp = await self._llm.generate(
                    "Condense these section summaries into one dense paragraph while "
                    "keeping all key facts and page citations (p. X):\n\n" + grp,
                    temperature=0.1,
                    max_tokens=450,
                )
                condensed.append(resp.content.strip())
            entries = condensed

        combined = "\n".join(entries)
        focus_clause = (
            f"Tailor the synthesis specifically to answer/focus on: {focus_query}\n"
            if focus_query
            else ""
        )
        prompt = (
            f"You are producing a production-grade executive summary of '{document_name}'.\n"
            f"Target maximum length: ~{max_words} words.\n"
            f"{focus_clause}"
            "Synthesize the section summaries below into:\n"
            "1. A cohesive, well-structured `executive_summary` citing page ranges like (p. 2-3).\n"
            "2. 5 to 8 concrete, non-redundant `key_takeaways` with page references.\n\n"
            f"Section Summaries:\n{combined}\n\n"
            "Return JSON strictly as:\n"
            '{"executive_summary": "...", "key_takeaways": ["...", "..."]}'
        )
        data, _ = await self._llm.generate_json(
            prompt,
            temperature=0.1,
            max_tokens=1200,
            fallback={
                "executive_summary": " ".join(s.summary for s in section_summaries[:3]),
                "key_takeaways": [
                    pt for s in section_summaries for pt in s.key_points[:1]
                ][:6],
            },
        )
        exec_summary = str(data.get("executive_summary") or "").strip()
        raw_tk = data.get("key_takeaways") or []
        takeaways = [str(t).strip() for t in raw_tk if isinstance(t, str) and t.strip()]
        return exec_summary, takeaways[:8]

    async def _run_iterative_refine(
        self,
        batches: list[_SummaryBatch],
        *,
        document_name: str,
        focus_query: str | None,
        max_words: int,
    ) -> tuple[str, list[str], list[SectionSummary]]:
        """
        Iterative Refine summarization: sequentially folds each batch into a
        rolling summary draft so evolving concepts stay narratively coherent.
        """
        rolling_draft = ""
        section_summaries: list[SectionSummary] = []

        for idx, batch in enumerate(batches, start=1):
            if idx == 1:
                prompt = (
                    f"Summarize Part 1/{len(batches)} of '{document_name}' "
                    f"({batch.section_title}, {batch.page_range}). Keep key facts and page citations.\n"
                    + (f"Focus: {focus_query}\n" if focus_query else "")
                    + f"\nText:\n{batch.text}\n\n"
                    'Return JSON strictly as: {"summary": "...", "key_points": ["..."]}'
                )
            else:
                prompt = (
                    f"You are refining a rolling summary of '{document_name}' (target ~{max_words} words).\n"
                    f"Existing Rolling Summary:\n{rolling_draft}\n\n"
                    f"Now integrate Part {idx}/{len(batches)} ({batch.section_title}, {batch.page_range}):\n"
                    f"{batch.text}\n\n"
                    + (f"Keep focus on: {focus_query}\n" if focus_query else "")
                    + "Preserve earlier important facts while integrating new evidence & page citations.\n"
                    'Return JSON strictly as: {"summary": "updated rolling summary", '
                    '"key_points": ["new key points from this section with (p. X)"]}'
                )

            data, _ = await self._llm.generate_json(
                prompt,
                temperature=0.1,
                max_tokens=700,
                fallback={
                    "summary": (rolling_draft + " " + batch.text[:250]).strip(),
                    "key_points": [f"{batch.section_title} ({batch.page_range})"],
                },
            )
            rolling_draft = str(data.get("summary") or rolling_draft).strip()
            pts = [
                str(p).strip()
                for p in (data.get("key_points") or [])
                if isinstance(p, str) and p.strip()
            ]
            section_summaries.append(
                SectionSummary(
                    section_title=batch.section_title,
                    page_range=batch.page_range,
                    summary=pts[0] if pts else batch.text[:220],
                    key_points=pts[:4],
                )
            )

        # Final polish into clean takeaways list
        all_points = [pt for s in section_summaries for pt in s.key_points]
        unique_takeaways = list(dict.fromkeys(all_points))[:8]
        return rolling_draft, unique_takeaways, section_summaries

    async def summarize(
        self,
        *,
        doc_id: str,
        mode: SummarizationMode = SummarizationMode.MAP_REDUCE,
        focus_query: str | None = None,
        max_words: int = 600,
    ) -> SummarizeResponse:
        """Execute long-document summarization in the selected architectural mode."""
        with measure_ms() as timer:
            doc = await self._sqlite.get_document(doc_id)
            if doc is None:
                raise ValueError(f"Document '{doc_id}' not found.")

            parent_chunks = await self._sqlite.get_document_parent_chunks(doc_id)
            if not parent_chunks:
                raise ValueError(f"Document '{doc_id}' has no indexed chunks.")

            # Query-Focused mode filters chunks using Hybrid Search before summarizing!
            if mode == SummarizationMode.QUERY_FOCUSED:
                effective_focus = (focus_query or "key findings, architecture, and conclusions").strip()
                cfg = RetrievalConfig(
                    doc_ids=[doc_id],
                    retrieval_top_k=18,
                    rerank_top_k=12,
                )
                hits, _ = await self._retriever.retrieve(
                    queries=[effective_focus], config=cfg
                )
                if hits:
                    hit_parent_ids = {h.parent_id for h in hits}
                    filtered = [p for p in parent_chunks if p.parent_id in hit_parent_ids]
                    if filtered:
                        parent_chunks = filtered
                focus_query = effective_focus

            batches = _group_into_batches(parent_chunks, max_tokens=_MAP_BATCH_MAX_TOKENS)
            total_tokens = sum(p.token_count for p in parent_chunks)

            if mode == SummarizationMode.REFINE:
                exec_summary, takeaways, section_summaries = await self._run_iterative_refine(
                    batches,
                    document_name=doc.filename,
                    focus_query=focus_query,
                    max_words=max_words,
                )
            else:
                # MAP_REDUCE (also powers QUERY_FOCUSED after hybrid filtering)
                sem = asyncio.Semaphore(_MAX_CONCURRENCY)
                section_summaries = list(
                    await asyncio.gather(
                        *(
                            self._map_single_batch(
                                b, focus_query=focus_query, semaphore=sem
                            )
                            for b in batches
                        )
                    )
                )
                exec_summary, takeaways = await self._hierarchical_reduce(
                    section_summaries,
                    document_name=doc.filename,
                    focus_query=focus_query,
                    max_words=max_words,
                )

            # Build clean downloadable Markdown report
            md_lines = [
                f"# Summary: {doc.filename}",
                f"**Mode:** `{mode.value}`"
                + (f" | **Focus:** {focus_query}" if focus_query else ""),
                "",
                "## Executive Summary",
                exec_summary,
                "",
                "## Key Takeaways",
                *[f"- {t}" for t in takeaways],
                "",
                "## Section-by-Section Breakdown",
            ]
            for sec in section_summaries:
                md_lines.append(f"### {sec.section_title} ({sec.page_range})")
                md_lines.append(sec.summary)
                for pt in sec.key_points:
                    md_lines.append(f"- {pt}")
                md_lines.append("")

            markdown_report = "\n".join(md_lines).strip()

        logger.info(
            "summarization_completed",
            doc_id=doc_id,
            mode=mode.value,
            batches=len(batches),
            tokens=total_tokens,
            duration_ms=timer.duration_ms,
        )

        return SummarizeResponse(
            doc_id=doc.doc_id,
            document_name=doc.filename,
            mode=mode,
            executive_summary=exec_summary,
            key_takeaways=takeaways,
            section_summaries=section_summaries,
            markdown_report=markdown_report,
            chunks_processed=len(parent_chunks),
            total_tokens_processed=total_tokens,
            duration_ms=timer.duration_ms,
        )
