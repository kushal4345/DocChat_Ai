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
from app.storage.relational_base import RelationalStore

logger = get_logger(__name__)

_MAP_BATCH_MAX_TOKENS = 2200
_REDUCE_MAX_TOKENS = 4200
_MAX_CONCURRENCY = 4

_ROADMAP_INTENT_HINTS = (
    "roadmap",
    "road map",
    "study plan",
    "learning path",
    "learning plan",
    "curriculum",
    "structure plan",
    "structured plan",
    "one by one",
    "one topic at a time",
    "topic by topic",
    "chapter by chapter",
    "how to read",
    "how to study",
    "order to learn",
)


def _is_roadmap_intent(focus_query: str | None) -> bool:
    if not focus_query:
        return False
    low = focus_query.lower()
    return any(hint in low for hint in _ROADMAP_INTENT_HINTS)


def _extract_document_skeleton(parent_chunks: list[ParentChunk]) -> str:
    """
    Build a whole-book structural skeleton (Table of Contents / early pages +
    evenly sampled ordered headings across the entire document) so the LLM can
    design a complete pedagogical Study Roadmap even for 600+ page textbooks!
    """
    if not parent_chunks:
        return ""

    ordered = sorted(parent_chunks, key=lambda c: (c.page_number, c.chunk_index))
    max_page = max(c.page_number for c in ordered)

    lines: list[str] = [f"Total indexed chunks: {len(ordered)} | Page span: p. 1-{max_page}", ""]

    # 1. Early pages (typically Table of Contents + Part overview + Chapter 1)
    lines.append("=== OPENING PAGES / TABLE OF CONTENTS EXCERPTS ===")
    toc_tokens = 0
    for ch in ordered[:18]:
        snippet = " ".join(ch.text.split())[:420]
        entry = f"[p. {ch.page_number} | {ch.section_title}] {snippet}"
        toks = count_tokens(entry)
        if toc_tokens + toks > 2200:
            break
        lines.append(entry)
        toc_tokens += toks

    # 2. Evenly spaced structural outline across the entire book
    lines.append("")
    lines.append("=== FULL DOCUMENT STRUCTURAL OUTLINE (ORDERED PAGE 1 -> END) ===")
    seen_titles: set[str] = set()
    outline_candidates: list[ParentChunk] = []
    for ch in ordered:
        key = f"{ch.section_title.strip().lower()}::{ch.page_number // 5}"
        if key not in seen_titles:
            seen_titles.add(key)
            outline_candidates.append(ch)

    max_outline = 55
    if len(outline_candidates) > max_outline:
        step = len(outline_candidates) / max_outline
        sampled = [outline_candidates[int(i * step)] for i in range(max_outline)]
    else:
        sampled = outline_candidates

    for ch in sampled:
        preview = " ".join(ch.text.split())[:180]
        lines.append(f"- p. {ch.page_number} | {ch.section_title}: {preview}")

    return "\n".join(lines)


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
        db_store: RelationalStore,
        hybrid_retriever: HybridRetriever,
    ) -> None:
        self._llm = llm
        self._db = db_store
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

    async def _run_study_roadmap(
        self,
        parent_chunks: list[ParentChunk],
        *,
        document_name: str,
        focus_query: str | None,
        max_words: int,
    ) -> tuple[str, list[str], list[SectionSummary], str | None]:
        """
        Synthesize an original, ChatGPT-grade progressive Study Roadmap grounded
        in the full document/book structure — filtering out front/back matter and
        generating a visual Mermaid learning-path diagram!
        """
        skeleton = _extract_document_skeleton(parent_chunks)
        goal_line = (
            f"Learner's Goal / Instructions: {focus_query}\n"
            if focus_query
            else "Learner's Goal: Master the core concepts of this document/book progressively, one topic at a time.\n"
        )
        prompt = (
            f"You are an expert technical mentor and curriculum designer creating a structured, "
            f"progressive Study Roadmap for '{document_name}' (target depth ~{max_words} words).\n"
            f"{goal_line}\n"
            "CRITICAL RULES:\n"
            "1. Use the document outline below as your authoritative reference, but DESIGN an original, "
            "pedagogically logical learning roadmap in your own clear words (do NOT copy raw chunks or noisy slide titles).\n"
            "2. EXCLUDE irrelevant front/back matter such as 'About the Authors', 'Copyright', 'Preface', "
            "'Acknowledgments', 'Colophon', 'Dedication', or 'Index'. Start directly from the first real conceptual topic.\n"
            "3. Organize the roadmap into 6 to 10 sequential, bite-sized Modules (e.g., 'Module 1: ...', 'Module 2: ...') "
            "ordered from foundational concepts to advanced applications so the learner can study one topic at a time.\n"
            "4. For each module, cite the approximate book page range like 'p. 1-42', explain WHY it matters at that stage, "
            "and list 3-5 concrete concepts + a hands-on mastery check.\n"
            "5. Generate a clean Mermaid flowchart (`flowchart TD`) visualizing the learning phases and module progression. "
            "ALWAYS quote node labels containing parentheses/colons/special chars like `M1[\"Module 1: Foundations (p. 1-40)\"]` "
            "and NEVER use HTML tags inside Mermaid labels.\n\n"
            f"Document Structure & Excerpts:\n{skeleton}\n\n"
            "Return STRICT JSON with this exact schema:\n"
            "{\n"
            '  "executive_summary": "2-4 sentence overview of the learning journey, prerequisites, and how to study this book effectively",\n'
            '  "key_takeaways": ["4-7 high-level learning outcomes / milestones the learner will achieve"],\n'
            '  "mermaid_diagram": "flowchart TD\\n    M1[\\"Module 1: ...\\"] --> M2[\\"Module 2: ...\\"]",\n'
            '  "modules": [\n'
            "    {\n"
            '      "section_title": "Module 1: Clear Concept Title",\n'
            '      "page_range": "p. 1-40",\n'
            '      "summary": "Why this topic comes first and what core mental model you will build.",\n'
            '      "key_points": ["Core concept 1", "Core concept 2", "Milestone: ..."]\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        fallback_modules = [
            SectionSummary(
                section_title=f"Module {idx + 1}: {ch.section_title}",
                page_range=f"p. {ch.page_number}",
                summary=ch.text[:240],
                key_points=[f"Study core concepts from {ch.section_title} (p. {ch.page_number})."],
            )
            for idx, ch in enumerate(parent_chunks[:6])
        ]
        data, _ = await self._llm.generate_json(
            prompt,
            temperature=0.2,
            max_tokens=2400,
            fallback={
                "executive_summary": f"A progressive, topic-by-topic study roadmap for {document_name}.",
                "key_takeaways": [m.section_title for m in fallback_modules],
                "mermaid_diagram": None,
                "modules": [m.model_dump() for m in fallback_modules],
            },
        )

        exec_summary = str(data.get("executive_summary") or "").strip() or (
            f"A structured, topic-by-topic learning roadmap for {document_name}."
        )
        takeaways = [
            str(t).strip()
            for t in (data.get("key_takeaways") or [])
            if isinstance(t, str) and t.strip()
        ][:8]

        raw_mermaid = data.get("mermaid_diagram")
        mermaid_diagram: str | None = None
        if isinstance(raw_mermaid, str) and raw_mermaid.strip():
            cleaned_m = raw_mermaid.strip()
            if cleaned_m.startswith("```"):
                cleaned_m = "\n".join(
                    ln for ln in cleaned_m.splitlines() if not ln.strip().startswith("```")
                ).strip()
            if cleaned_m:
                mermaid_diagram = cleaned_m

        modules: list[SectionSummary] = []
        for raw_mod in data.get("modules") or []:
            if not isinstance(raw_mod, dict):
                continue
            title = str(raw_mod.get("section_title") or "").strip()
            if not title:
                continue
            page_range = str(raw_mod.get("page_range") or "p. 1").strip()
            summary = str(raw_mod.get("summary") or "").strip()
            pts = [
                str(p).strip()
                for p in (raw_mod.get("key_points") or [])
                if isinstance(p, str) and p.strip()
            ][:6]
            modules.append(
                SectionSummary(
                    section_title=title,
                    page_range=page_range,
                    summary=summary,
                    key_points=pts,
                )
            )

        if not modules:
            modules = fallback_modules

        if not mermaid_diagram and modules:
            diagram_lines = ["flowchart TD"]
            for idx, mod in enumerate(modules[:10], start=1):
                safe_label = (
                    mod.section_title.replace('"', "'")
                    .replace("\n", " ")
                    .strip()[:60]
                )
                diagram_lines.append(f'    M{idx}["{safe_label}"]')
                if idx > 1:
                    diagram_lines.append(f"    M{idx - 1} --> M{idx}")
            mermaid_diagram = "\n".join(diagram_lines)

        return exec_summary, takeaways, modules, mermaid_diagram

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
            doc = await self._db.get_document(doc_id)
            if doc is None:
                raise ValueError(f"Document '{doc_id}' not found.")

            parent_chunks = await self._db.get_document_parent_chunks(doc_id)
            if not parent_chunks:
                raise ValueError(f"Document '{doc_id}' has no indexed chunks.")

            # Auto-upgrade to Study Roadmap if explicitly selected OR requested in Topic Summary
            effective_mode = (
                SummarizationMode.STUDY_ROADMAP
                if (
                    mode == SummarizationMode.STUDY_ROADMAP
                    or (mode == SummarizationMode.QUERY_FOCUSED and _is_roadmap_intent(focus_query))
                )
                else mode
            )

            mermaid_diagram: str | None = None
            total_tokens = sum(p.token_count for p in parent_chunks)
            batches_count = 1

            if effective_mode == SummarizationMode.STUDY_ROADMAP:
                exec_summary, takeaways, section_summaries, mermaid_diagram = (
                    await self._run_study_roadmap(
                        parent_chunks,
                        document_name=doc.filename,
                        focus_query=focus_query,
                        max_words=max_words,
                    )
                )
            else:
                # Query-Focused mode filters chunks using Hybrid Search before summarizing!
                if effective_mode == SummarizationMode.QUERY_FOCUSED:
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
                batches_count = len(batches)
                total_tokens = sum(p.token_count for p in parent_chunks)

                if effective_mode == SummarizationMode.REFINE:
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
            heading_prefix = (
                "Study Roadmap" if effective_mode == SummarizationMode.STUDY_ROADMAP else "Summary"
            )
            breakdown_heading = (
                "## Step-by-Step Learning Modules"
                if effective_mode == SummarizationMode.STUDY_ROADMAP
                else "## Section-by-Section Breakdown"
            )
            md_lines = [
                f"# {heading_prefix}: {doc.filename}",
                f"**Mode:** `{effective_mode.value}`"
                + (f" | **Focus:** {focus_query}" if focus_query else ""),
                "",
                "## Overview" if effective_mode == SummarizationMode.STUDY_ROADMAP else "## Executive Summary",
                exec_summary,
                "",
            ]
            if mermaid_diagram:
                md_lines.extend(
                    [
                        "## Visual Learning Path",
                        "```mermaid",
                        mermaid_diagram,
                        "```",
                        "",
                    ]
                )
            md_lines.extend(
                [
                    "## Learning Outcomes"
                    if effective_mode == SummarizationMode.STUDY_ROADMAP
                    else "## Key Takeaways",
                    *[f"- {t}" for t in takeaways],
                    "",
                    breakdown_heading,
                ]
            )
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
            mode=effective_mode.value,
            batches=batches_count,
            tokens=total_tokens,
            duration_ms=timer.duration_ms,
        )

        return SummarizeResponse(
            doc_id=doc.doc_id,
            document_name=doc.filename,
            mode=effective_mode,
            executive_summary=exec_summary,
            key_takeaways=takeaways,
            section_summaries=section_summaries,
            mermaid_diagram=mermaid_diagram,
            markdown_report=markdown_report,
            chunks_processed=len(parent_chunks),
            total_tokens_processed=total_tokens,
            duration_ms=timer.duration_ms,
        )
