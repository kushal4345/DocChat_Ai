"""
===============================================================================
CRAG RELEVANCE GRADER & SELF-RAG FAITHFULNESS / HALLUCINATION VERIFIER
===============================================================================
RAG Learning Note:
These two papers transformed static RAG into self-correcting **Agentic RAG**:

1. CRAG — Corrective Retrieval-Augmented Generation (Yan et al., 2024):
   Before trusting retrieved chunks and passing them to the generator, a grader
   inspects every candidate chunk and classifies it as:
     - `relevant`   : Directly contains evidence answering the query
     - `ambiguous`  : Partially related context
     - `irrelevant` : Noise / wrong topic (drop it!)
   If the retrieved set lacks enough `relevant` chunks, CRAG triggers a
   **corrective action**: rewrite/broaden the query and re-retrieve instead of
   letting the LLM hallucinate from bad context!

2. Self-RAG — Self-Reflective RAG (Asai et al., 2023):
   After generating a cited draft answer, a verification step checks two axes:
     - **IS-SUP (Faithfulness / Groundedness)**: Is every factual claim in the
       answer strictly entailed by the cited `[SOURCE N]` passages?
     - **IS-USE (Answer Usefulness)**: Does the answer actually address the
       user's question?
   If unsupported claims (hallucinations!) are detected, the orchestrator runs
   a strict grounded regeneration pass using the verifier's exact critique!
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.models.schemas import RetrievedChunk, VerificationResult
from app.providers.base import LLMProvider


@dataclass
class CRAGGradeOutcome:
    """Result of CRAG grading across candidate chunks."""

    kept_chunks: list[RetrievedChunk] = field(default_factory=list)
    dropped_count: int = 0
    relevant_count: int = 0
    ambiguous_count: int = 0
    needs_correction: bool = False
    needs_web_supplement: bool = False
    refined_query: str | None = None
    web_search_query: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CRAGGrader:
    """Corrective RAG (CRAG) chunk relevance evaluator & query refiner."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def grade_chunks(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        enable_web_search: bool = False,
    ) -> CRAGGradeOutcome:
        """
        Grade retrieved chunks as relevant / ambiguous / irrelevant.
        Signals `needs_correction=True` if local evidence is weak, AND
        signals `needs_web_supplement=True` when `enable_web_search=True` and
        the query also needs external/market/live web facts absent from docs!
        """
        if not chunks:
            return CRAGGradeOutcome(
                needs_correction=True,
                needs_web_supplement=enable_web_search,
                refined_query=query,
                web_search_query=query if enable_web_search else None,
            )

        formatted = "\n\n".join(
            f"[CHUNK {i}] ({c.document_name} | {c.section_title} | p.{c.page_number}):\n{c.text[:450]}"
            for i, c in enumerate(chunks)
        )
        web_supplement_instructions = (
            "\nAlso evaluate `needs_web_supplement` (boolean): set to true if the Query asks "
            "about external platforms, competitors, market pricing, live/current events, or "
            "other outside facts that are NOT covered by these local document chunks (even if "
            "some chunks cover the user's own project/document!). If true, provide a concise, "
            "public `web_search_query` targeting ONLY the missing external info (strip internal "
            "project names).\n"
            if enable_web_search
            else ""
        )
        web_schema_fields = (
            ', "needs_web_supplement": false, "web_search_query": "optional clean public web search query"'
            if enable_web_search
            else ""
        )
        prompt = (
            "You are a CRAG (Corrective RAG) retrieval relevance grader.\n"
            "Grade each chunk's usefulness for answering the Query as strictly one of:\n"
            '- "relevant"   : directly contains facts needed to answer the query (including the user\'s document side of a comparison)\n'
            '- "ambiguous"  : somewhat related background context\n'
            '- "irrelevant" : unrelated or off-topic\n'
            f"{web_supplement_instructions}\n"
            f"Query: {query}\n\n"
            f"Chunks:\n{formatted}\n\n"
            "Return JSON strictly as:\n"
            '{"grades": [{"index": 0, "grade": "relevant", "reason": "brief reason"}], '
            f'"refined_query": "optional better local search query if evidence is weak"{web_schema_fields}}}'
        )

        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=600,
            fallback={"grades": []},
        )

        grade_map: dict[int, str] = {}
        for item in data.get("grades", []):
            if isinstance(item, dict) and "index" in item:
                g = str(item.get("grade", "ambiguous")).lower().strip()
                if g not in ("relevant", "ambiguous", "irrelevant"):
                    g = "ambiguous"
                try:
                    grade_map[int(item["index"])] = g
                except (TypeError, ValueError):
                    continue

        kept: list[RetrievedChunk] = []
        relevant_count = 0
        ambiguous_count = 0
        dropped = 0

        for idx, ch in enumerate(chunks):
            grade = grade_map.get(idx, "relevant" if ch.final_score >= 0.45 else "ambiguous")
            copy = ch.model_copy()
            copy.crag_grade = grade
            if grade == "relevant":
                relevant_count += 1
                kept.append(copy)
            elif grade == "ambiguous":
                ambiguous_count += 1
                kept.append(copy)
            else:
                dropped += 1

        # Trigger corrective re-retrieval if ZERO chunks were graded relevant
        # OR fewer than 30% of chunks were relevant while majority were dropped.
        relevant_ratio = relevant_count / max(1, len(chunks))
        needs_correction = relevant_count == 0 or (relevant_ratio < 0.3 and dropped >= 2)

        # Prioritize `relevant` before `ambiguous`
        kept.sort(
            key=lambda c: (1 if c.crag_grade == "relevant" else 0, c.final_score),
            reverse=True,
        )

        refined = str(data.get("refined_query") or "").strip() or None
        needs_web = bool(enable_web_search and data.get("needs_web_supplement", False))
        web_query = (
            str(data.get("web_search_query") or "").strip() or None
            if enable_web_search
            else None
        )
        return CRAGGradeOutcome(
            kept_chunks=kept,
            dropped_count=dropped,
            relevant_count=relevant_count,
            ambiguous_count=ambiguous_count,
            needs_correction=needs_correction,
            needs_web_supplement=needs_web,
            refined_query=refined,
            web_search_query=web_query,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


class SelfRAGVerifier:
    """Self-RAG Hallucination (Faithfulness) & Answer Usefulness verifier."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def verify(
        self,
        *,
        query: str,
        formatted_context: str,
        draft_answer: str,
    ) -> tuple[VerificationResult, int, int]:
        """Verify whether `draft_answer` is strictly grounded in `formatted_context`."""
        if not formatted_context.strip():
            return (
                VerificationResult(
                    is_grounded=True,
                    faithfulness_score=1.0,
                    usefulness_score=0.9,
                    reasoning="Direct answer with no document claims to verify.",
                ),
                0,
                0,
            )

        prompt = (
            "You are a Self-RAG Hallucination & Groundedness Verifier.\n"
            "Inspect the Draft Answer against the Retrieved Sources (which may include both "
            "uploaded Document sources and live Web Search sources).\n"
            "1. Check if the factual claims in Draft Answer are supported by Retrieved Sources.\n"
            "2. Do NOT penalize transparent provenance framing (e.g., stating that something is "
            "not in the uploaded documents and was retrieved from web search), clear comparative "
            "synthesis across Document + Web sources, or straightforward arithmetic/currency "
            "comparisons based on figures in the sources.\n"
            "3. List ONLY truly fabricated or contradicted factual claims.\n"
            "4. Score `faithfulness_score` (0.0 to 1.0) and `usefulness_score` (0.0 to 1.0).\n\n"
            f"User Query: {query}\n\n"
            f"Retrieved Sources:\n{formatted_context[:6500]}\n\n"
            f"Draft Answer:\n{draft_answer}\n\n"
            "Return JSON strictly as:\n"
            '{"is_grounded": true, "faithfulness_score": 0.95, "usefulness_score": 0.92, '
            '"unsupported_claims": [], "reasoning": "one concise sentence"}'
        )

        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=450,
            fallback={
                "is_grounded": True,
                "faithfulness_score": 0.85,
                "usefulness_score": 0.85,
                "unsupported_claims": [],
                "reasoning": "Verification fallback accepted draft.",
            },
        )

        faith = max(0.0, min(1.0, float(data.get("faithfulness_score", 0.85))))
        useful = max(0.0, min(1.0, float(data.get("usefulness_score", 0.85))))
        unsupported = [
            str(u).strip()
            for u in (data.get("unsupported_claims") or [])
            if isinstance(u, str) and u.strip()
        ]
        is_grounded = bool(data.get("is_grounded", faith >= 0.7)) and faith >= 0.65

        return (
            VerificationResult(
                is_grounded=is_grounded,
                faithfulness_score=round(faith, 3),
                usefulness_score=round(useful, 3),
                unsupported_claims=unsupported,
                reasoning=str(data.get("reasoning") or "").strip(),
            ),
            resp.prompt_tokens,
            resp.completion_tokens,
        )
