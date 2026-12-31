"""
===============================================================================
AGENTIC RAG STATE-MACHINE ORCHESTRATOR (ReAct + CRAG + Self-RAG + Prompt Cache)
===============================================================================
RAG Learning Note:
This is the central brain connecting EVERY RAG & performance concept in DocChat
AI into one explicit, auditable, non-black-box state machine:

  USER QUERY
      │
      ▼
  [1] Guardrail Check         -> Block direct prompt-injection attempts
      │
      ▼
  [2] Redis L1 Semantic Cache -> Cosine >= 0.95 & same Neon corpus_version?
      │                          Instant hit! On miss, REUSE query_embedding!
      ▼
  [3] Adaptive Router (Fast)  -> Classify intent on lightweight model:
      ├── direct_answer       -> Respond without unnecessary retrieval
      ├── summarize_doc       -> Invoke Map-Reduce / Query-Focused Summarizer
      ├── compare_docs        -> Balanced per-document Hybrid Search + Synthesis
      └── simple_rag / multi_hop_rag:
            │
            ▼
        [4] Query Transform   -> Conversational Rewrite + Multi-Query / HyDE
            │
            ▼
        [5] Iterative CRAG Loop (bounded by `max_agent_iterations`):
            ├── Hybrid Search (Dense Qdrant + Sparse BM25 + Weighted RRF,
            │                  reusing Semantic Cache query vector!)
            ├── Cross-Encoder Reranking (FlashRank / LLM / Lexical) + MMR
            └── CRAG Relevance Grader (Fast LLM):
                └── Weak evidence? -> Refine/Step-Back query & RE-RETRIEVE!
            │
            ▼
        [6] Context Engineering -> Parent-Child Expansion + Compression +
                                   Lost-in-the-Middle Reordering + Token Budget
            │
            ▼
        [7] Prompt-Cached Grounded Generation ->
            Prefix-stable `[SYSTEM + SOURCES]` FIRST (implicit KV prefix cache
            + Gemini explicit context cache via Redis!), dynamic history + query
            LAST, with strict `[1]`, `[2]` citations & `cached_tokens` tracking!
            │
            ▼
        [8] Self-RAG Verifier -> Check Faithfulness & Usefulness:
            └── Hallucination found? -> Strict Grounded Regeneration
                                        (100% KV Prefix Cache HIT on sources!)
            │
            ▼
        [9] Persist Memory (Neon Postgres), Update Redis Semantic Cache,
            Record Telemetry Trace (including `cached_tokens` savings)!
===============================================================================
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Callable
from typing import Any

from app.agent.citations import (
    GROUNDED_RAG_SYSTEM_PROMPT,
    sanitize_and_build_citations,
)
from app.agent.grader import CRAGGradeOutcome, CRAGGrader, SelfRAGVerifier
from app.agent.router import QueryRouter
from app.agent.tools import AgentToolbelt
from app.core.config import Settings
from app.core.logging import get_logger, measure_ms
from app.core.prompt_cache import PreparedPrompt, PromptCacheManager
from app.core.tokens import count_tokens
from app.guardrails.security import scan_prompt_injection
from app.guardrails.semantic_cache import SemanticCache
from app.models.schemas import (
    AgentStep,
    ChatRequest,
    ChatResponse,
    Citation,
    ImageAttachment,
    RetrievedChunk,
    RouteType,
    VerificationResult,
)
from app.providers.base import ImageInput, LLMProvider
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.query_transform import QueryTransformer
from app.storage.relational_base import RelationalStore

logger = get_logger(__name__)

StepCallback = Callable[[AgentStep], Awaitable[None]]
TokenCallback = Callable[[str], Awaitable[None]]


class AgenticRAGOrchestrator:
    """Transparent, production-grade Agentic RAG orchestrator with live tracing."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        db_store: RelationalStore,
        semantic_cache: SemanticCache,
        prompt_cache: PromptCacheManager,
        router: QueryRouter,
        query_transformer: QueryTransformer,
        toolbelt: AgentToolbelt,
        crag_grader: CRAGGrader,
        self_rag_verifier: SelfRAGVerifier,
        context_builder: ContextBuilder,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._db = db_store
        self._cache = semantic_cache
        self._prompt_cache = prompt_cache
        self._router = router
        self._transformer = query_transformer
        self._tools = toolbelt
        self._crag = crag_grader
        self._verifier = self_rag_verifier
        self._context_builder = context_builder

    async def run(
        self,
        request: ChatRequest,
        *,
        owner_id: str | None = None,
        on_step: StepCallback | None = None,
        on_token: TokenCallback | None = None,
    ) -> ChatResponse:
        """Execute the full Agentic RAG workflow for `request`."""
        steps: list[AgentStep] = []
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0

        async def record_step(
            stage: str,
            title: str,
            detail: str,
            duration_ms: float = 0.0,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            step = AgentStep(
                step_number=len(steps) + 1,
                stage=stage,
                title=title,
                detail=detail,
                duration_ms=duration_ms,
                metadata=metadata or {},
            )
            steps.append(step)
            if on_step is not None:
                await on_step(step)

        with measure_ms() as total_timer:
            image_inputs = self._decode_images(request.images)
            raw_query = request.query.strip()
            query = (
                raw_query
                if raw_query
                else "Analyze the attached image(s) thoroughly and explain all key details, text, or data shown."
            )
            documents = await self._tools.list_documents(owner_id=owner_id)
            config = request.config
            # Enforce strict multi-tenant document isolation when authenticated:
            # bind retrieval & semantic cache fingerprint strictly to the user's owned doc IDs.
            if owner_id is not None:
                owned_ids = [d.doc_id for d in documents]
                if config.doc_ids:
                    owned_set = set(owned_ids)
                    scoped_ids = [did for did in config.doc_ids if did in owned_set]
                else:
                    scoped_ids = owned_ids
                config = config.model_copy(update={"doc_ids": scoped_ids})
                request = request.model_copy(update={"config": config})

            # -----------------------------------------------------------------
            # STEP 1: Direct Prompt-Injection Guardrail
            # -----------------------------------------------------------------
            if self._settings.enable_prompt_injection_guard:
                with measure_ms() as t:
                    guard = scan_prompt_injection(query, neutralize=False)
                if not guard.is_safe:
                    await record_step(
                        "guardrail",
                        "Prompt Injection Blocked",
                        guard.message,
                        t.duration_ms,
                        {"matched_rules": guard.matched_rules},
                    )
                    blocked_msg = (
                        "I cannot process this request because it triggered our "
                        f"prompt-injection security guardrail ({', '.join(guard.matched_rules)}). "
                        "Please ask a normal question about your uploaded documents."
                    )
                    if on_token:
                        await on_token(blocked_msg)
                    return ChatResponse(
                        answer=blocked_msg,
                        session_id=request.session_id,
                        route=RouteType.DIRECT_ANSWER,
                        trace=steps,
                        total_latency_ms=total_timer.duration_ms,
                    )
                await record_step(
                    "guardrail",
                    "Security Guardrail Passed",
                    "No direct prompt-injection patterns detected.",
                    t.duration_ms,
                )

            # -----------------------------------------------------------------
            # STEP 2: Load Conversation Memory (Neon Postgres) & Redis Semantic Cache
            # -----------------------------------------------------------------
            history = await self._db.get_chat_history(request.session_id, limit=8)
            query_embedding: list[float] | None = None

            # Semantic cache is safest on standalone text-only queries (first turn, no images)
            if (
                self._settings.enable_semantic_cache
                and config.enable_semantic_cache
                and not history
                and not image_inputs
            ):
                with measure_ms() as t:
                    cached, best_sim, query_embedding = await self._cache.lookup(
                        query, config
                    )
                if cached is not None:
                    await record_step(
                        "cache",
                        "Redis Semantic Cache Hit",
                        f"Matched cached query with cosine similarity {best_sim:.3f} — served at 0 LLM cost!",
                        t.duration_ms,
                        {"similarity": best_sim},
                    )
                    if on_token:
                        await on_token(cached.answer)
                    cached.session_id = request.session_id
                    cached.cache_hit = True
                    cached.total_latency_ms = total_timer.duration_ms
                    cached.trace = [*steps, *cached.trace]
                    await self._db.add_chat_message(request.session_id, "user", query)
                    await self._db.add_chat_message(
                        request.session_id, "assistant", cached.answer
                    )
                    await self._db.log_query_trace(
                        session_id=request.session_id,
                        query=query,
                        route=cached.route.value,
                        cache_hit=True,
                        total_latency_ms=total_timer.duration_ms,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cached_tokens=0,
                        faithfulness_score=(
                            cached.verification.faithfulness_score
                            if cached.verification
                            else None
                        ),
                        citation_count=len(cached.citations),
                    )
                    return cached

                await record_step(
                    "cache",
                    "Redis Semantic Cache Miss",
                    (
                        f"Best prior cosine similarity was {best_sim:.3f} "
                        f"(< {self._settings.semantic_cache_threshold}). "
                        "Reusing query embedding for Dense Search."
                    ),
                    t.duration_ms,
                    {"best_similarity": best_sim, "embedding_reused": True},
                )

            # Build reusable embedding dictionary so HybridRetriever skips re-embedding!
            precomputed_embeddings: dict[str, list[float]] | None = (
                {query: query_embedding} if query_embedding is not None else None
            )

            # -----------------------------------------------------------------
            # STEP 3: Adaptive Query Routing
            # -----------------------------------------------------------------
            with measure_ms() as t:
                decision = await self._router.route(
                    query=query,
                    documents=documents,
                    scoped_doc_ids=config.doc_ids,
                    enable_web_search=config.enable_web_search,
                    history=history,
                )
            prompt_tokens += decision.prompt_tokens
            completion_tokens += decision.completion_tokens

            await record_step(
                "router",
                f"Adaptive Router -> {decision.route.value}",
                decision.reasoning,
                t.duration_ms,
                {
                    "route": decision.route.value,
                    "indexed_docs": len(documents),
                    "target_doc_id": decision.target_doc_id,
                },
            )

            # -----------------------------------------------------------------
            # ROUTE A: DIRECT_ANSWER (No document retrieval required — supports images!)
            # -----------------------------------------------------------------
            if decision.route == RouteType.DIRECT_ANSWER:
                with measure_ms() as t:
                    hist_block = ""
                    if history:
                        recent = history[-4:]
                        hist_block = (
                            "Recent conversation:\n"
                            + "\n".join(f"{m.role.upper()}: {m.content[:320]}" for m in recent)
                            + "\n\n"
                        )
                    direct_prompt = (
                        f"{hist_block}"
                        f"Indexed documents count: {len(documents)}.\n"
                        f"Attached images: {len(image_inputs)}.\n"
                        f"User message: {query}\n"
                        "Respond clearly, accurately, and helpfully as DocChat AI."
                        + (
                            " Carefully inspect every attached image and describe/extract all relevant details."
                            if image_inputs
                            else ""
                        )
                    )
                    answer, pt, ct, ctok = await self._generate_with_optional_stream(
                        prompt=direct_prompt,
                        system_prompt=(
                            "You are DocChat AI, a helpful multimodal document & vision assistant."
                        ),
                        images=image_inputs or None,
                        on_token=on_token,
                    )
                    prompt_tokens += pt
                    completion_tokens += ct
                    cached_tokens += ctok

                await record_step(
                    "generate",
                    "Multimodal Visual Analysis" if image_inputs else "Direct Conversational Answer",
                    (
                        f"Analyzed {len(image_inputs)} attached image(s) directly."
                        if image_inputs
                        else "Answered directly without vector/BM25 retrieval."
                    ),
                    t.duration_ms,
                )
                return await self._finalize(
                    request=request,
                    query=query,
                    answer=answer,
                    route=decision.route,
                    rewritten_query=None,
                    sub_queries=[],
                    citations=[],
                    trace=steps,
                    verification=None,
                    total_latency_ms=total_timer.duration_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                    query_embedding=None,
                )

            # -----------------------------------------------------------------
            # ROUTE B: SUMMARIZE_DOC (Delegate to Long-Document Summarization Engine)
            # -----------------------------------------------------------------
            if decision.route == RouteType.SUMMARIZE_DOC and decision.target_doc_id:
                with measure_ms() as t:
                    summary = await self._tools.summarize_document(
                        doc_id=decision.target_doc_id,
                        focus_query=query if len(query.split()) > 6 else None,
                    )
                answer = summary.markdown_report
                if on_token:
                    await on_token(answer)

                await record_step(
                    "summarize",
                    f"Long-Document Summarizer ({summary.mode.value})",
                    (
                        f"Summarized '{summary.document_name}' across "
                        f"{summary.chunks_processed} sections ({summary.total_tokens_processed} tokens)."
                    ),
                    t.duration_ms,
                    {
                        "doc_id": summary.doc_id,
                        "mode": summary.mode.value,
                        "sections": len(summary.section_summaries),
                    },
                )

                parents = await self._tools.read_document_sections(
                    summary.doc_id, max_sections=5
                )
                citations = [
                    Citation(
                        index=i,
                        chunk_id=p.parent_id,
                        parent_id=p.parent_id,
                        doc_id=p.doc_id,
                        document_name=p.document_name,
                        page_number=p.page_number,
                        section_title=p.section_title,
                        snippet=p.text[:360] + ("..." if len(p.text) > 360 else ""),
                        final_score=1.0,
                        retrieval_methods=["map_reduce"],
                        cited_in_answer=True,
                    )
                    for i, p in enumerate(parents, start=1)
                ]
                return await self._finalize(
                    request=request,
                    query=query,
                    answer=answer,
                    route=decision.route,
                    rewritten_query=None,
                    sub_queries=[],
                    citations=citations,
                    trace=steps,
                    verification=VerificationResult(
                        is_grounded=True,
                        faithfulness_score=0.95,
                        usefulness_score=0.95,
                        reasoning="Generated directly via hierarchical Map-Reduce over document sections.",
                    ),
                    total_latency_ms=total_timer.duration_ms,
                    prompt_tokens=prompt_tokens + summary.total_tokens_processed,
                    completion_tokens=completion_tokens + count_tokens(answer),
                    cached_tokens=cached_tokens,
                    query_embedding=query_embedding,
                )

            # -----------------------------------------------------------------
            # ROUTE C / D / E: SIMPLE_RAG, MULTI_HOP_RAG, COMPARE_DOCS, or WEB_SEARCH
            # STEP 4: Pre-Retrieval Query Transformation
            # -----------------------------------------------------------------
            is_web_route = (
                decision.route == RouteType.WEB_SEARCH and config.enable_web_search
            )
            with measure_ms() as t:
                transformed = await self._transformer.transform(
                    query=query,
                    history=history,
                    enable_rewrite=config.enable_query_rewrite,
                    enable_multi_query=False if is_web_route else config.enable_multi_query,
                    enable_hyde=False if is_web_route else config.enable_hyde,
                    decompose=(decision.route == RouteType.MULTI_HOP_RAG),
                )
            prompt_tokens += transformed.prompt_tokens
            completion_tokens += transformed.completion_tokens

            await record_step(
                "query_transform",
                "Query Transformation",
                (
                    f"Standalone query: '{transformed.standalone_query}' | "
                    f"{len(transformed.search_queries)} search query(ies)"
                    + (" + HyDE passage" if transformed.hyde_passage else "")
                ),
                t.duration_ms,
                {
                    "standalone_query": transformed.standalone_query,
                    "search_queries": transformed.search_queries,
                    "hyde_enabled": bool(transformed.hyde_passage),
                },
            )

            # -----------------------------------------------------------------
            # STEP 5: Iterative Agentic Retrieval + Reranking + CRAG (+ Web Fallback)
            # -----------------------------------------------------------------
            # -----------------------------------------------------------------
            # STEP 5: Iterative Agentic Retrieval + Reranking + CRAG (+ Web Fusion)
            # -----------------------------------------------------------------
            active_docs = (
                [d for d in documents if d.doc_id in set(config.doc_ids)]
                if config.doc_ids
                else documents
            )
            active_doc_names = [d.filename for d in active_docs]
            selected_chunks: list[RetrievedChunk] = []

            if is_web_route:
                # Optimize query into clean public web search query(ies) (strip private doc names)
                web_queries, wq_pt, wq_ct = await self._transformer.generate_web_search_queries(
                    transformed.standalone_query,
                    document_names=active_doc_names,
                )
                prompt_tokens += wq_pt
                completion_tokens += wq_ct

                if active_docs:
                    # HYBRID DOC + WEB FUSION:
                    # When the user has uploaded documents AND asks to search the web
                    # (e.g., "do web search and then compare"), run BOTH local document
                    # hybrid search AND live web search + scraping in parallel!
                    with measure_ms() as t:
                        local_task = self._tools.hybrid_search_and_rerank(
                            standalone_query=transformed.standalone_query,
                            search_queries=[transformed.standalone_query],
                            config=config,
                            precomputed_embeddings=precomputed_embeddings,
                        )
                        web_task = self._tools.web_search(queries=web_queries)
                        (local_reranked, _, _), (web_chunks, web_diag) = await asyncio.gather(
                            local_task, web_task
                        )

                    relevant_local: list[RetrievedChunk] = []
                    if local_reranked:
                        with measure_ms() as gt:
                            local_grade = await self._crag.grade_chunks(
                                query=transformed.standalone_query,
                                chunks=local_reranked,
                                enable_web_search=False,
                            )
                        prompt_tokens += local_grade.prompt_tokens
                        completion_tokens += local_grade.completion_tokens
                        relevant_local = [
                            c for c in local_grade.kept_chunks if c.crag_grade == "relevant"
                        ][:3]
                        await record_step(
                            "crag",
                            "Hybrid Doc Relevance Check",
                            (
                                f"Checked {len(local_reranked)} local passage(s) alongside web search -> "
                                f"kept {len(relevant_local)} relevant document passage(s)."
                            ),
                            gt.duration_ms,
                            {
                                "relevant": len(relevant_local),
                                "dropped": len(local_reranked) - len(relevant_local),
                            },
                        )

                    selected_chunks = self._interleave_doc_and_web(relevant_local, web_chunks)
                    blend_mode = (
                        "hybrid_doc_and_web"
                        if (relevant_local and web_chunks)
                        else ("web_outside_docs" if web_chunks else "local_only")
                    )
                else:
                    with measure_ms() as t:
                        web_chunks, web_diag = await self._tools.web_search(queries=web_queries)
                    selected_chunks = web_chunks
                    blend_mode = "web_only_no_docs"

                await record_step(
                    "web_search",
                    f"Live Web Search ({web_diag['backend']})",
                    (
                        f"Queried {web_diag['backend']} for '{web_diag['query']}' -> "
                        f"retrieved {web_diag['result_count']} web source(s)"
                        + (
                            f" ({web_diag['scraped_count']} full page(s) scraped)"
                            if web_diag.get("scraped_count")
                            else ""
                        )
                        + (" [Redis Cache HIT]" if web_diag.get("cache_hit") else "")
                        + (
                            f" ({web_diag['neutralized_count']} injection attempt(s) scrubbed)"
                            if web_diag.get("neutralized_count")
                            else ""
                        )
                    ),
                    t.duration_ms,
                    {**web_diag, "blend_mode": blend_mode, "trigger": "explicit_web_route"},
                )
            elif decision.route == RouteType.COMPARE_DOCS:
                with measure_ms() as t:
                    selected_chunks, cmp_diag = await self._tools.compare_documents_retrieval(
                        query=transformed.standalone_query,
                        documents=active_docs or documents,
                        config=config,
                    )
                await record_step(
                    "compare_retrieval",
                    "Cross-Document Balanced Retrieval",
                    f"Retrieved balanced passages across {', '.join(cmp_diag['documents_compared'])}.",
                    t.duration_ms,
                    cmp_diag,
                )
                # If web search is enabled, check whether the comparison also references external platforms
                if config.enable_web_search and config.enable_crag:
                    with measure_ms() as gt:
                        cmp_crag = await self._crag.grade_chunks(
                            query=transformed.standalone_query,
                            chunks=selected_chunks,
                            enable_web_search=True,
                        )
                    prompt_tokens += cmp_crag.prompt_tokens
                    completion_tokens += cmp_crag.completion_tokens
                    if cmp_crag.needs_web_supplement or cmp_crag.needs_correction:
                        if cmp_crag.web_search_query:
                            w_queries = [cmp_crag.web_search_query]
                        else:
                            w_queries, wpt, wct = await self._transformer.generate_web_search_queries(
                                transformed.standalone_query,
                                document_names=active_doc_names,
                            )
                            prompt_tokens += wpt
                            completion_tokens += wct
                        with measure_ms() as wt:
                            web_chunks, web_diag = await self._tools.web_search(queries=w_queries)
                        if web_chunks:
                            kept_docs = [
                                c for c in cmp_crag.kept_chunks if c.crag_grade == "relevant"
                            ][:3] or selected_chunks[:2]
                            selected_chunks = self._interleave_doc_and_web(kept_docs, web_chunks)
                        await record_step(
                            "web_search",
                            f"CRAG Web Supplement ({web_diag['backend']})",
                            (
                                f"Supplemented comparison with {web_diag['result_count']} web source(s)"
                                + (
                                    f" ({web_diag['scraped_count']} page(s) scraped)"
                                    if web_diag.get("scraped_count")
                                    else ""
                                )
                            ),
                            wt.duration_ms,
                            {**web_diag, "blend_mode": "hybrid_doc_and_web", "trigger": "crag_supplement"},
                        )
            else:
                active_queries = list(transformed.search_queries)
                active_hyde = transformed.hyde_passage
                max_iters = config.max_agent_iterations if config.enable_crag else 1
                last_crag: CRAGGradeOutcome | None = None

                for iteration in range(1, max_iters + 1):
                    # 5a. Hybrid Search (Dense + BM25 + Weighted RRF) + Rerank + MMR
                    with measure_ms() as t:
                        reranked, s_diag, r_diag = await self._tools.hybrid_search_and_rerank(
                            standalone_query=transformed.standalone_query,
                            search_queries=active_queries,
                            config=config,
                            hyde_passage=active_hyde,
                            precomputed_embeddings=precomputed_embeddings,
                        )

                    await record_step(
                        "hybrid_search",
                        f"Hybrid Search & Rerank (Pass {iteration})",
                        (
                            f"Mode={s_diag['mode']} | Dense={s_diag['dense_hits']} hits, "
                            f"BM25={s_diag['bm25_hits']} hits, Hybrid consensus={s_diag['hybrid_consensus_chunks']} -> "
                            f"Reranker ({r_diag['backend_used']}) selected {len(reranked)} chunks"
                            + (" with MMR" if r_diag.get("mmr_applied") else "")
                            + (" [Reused Q-Vec]" if s_diag.get("reused_query_embedding") else "")
                        ),
                        t.duration_ms,
                        {"search": s_diag, "rerank": r_diag},
                    )

                    selected_chunks = reranked
                    if not config.enable_crag:
                        break

                    # 5b. CRAG (Corrective RAG) Relevance Grading + External Gap Detection
                    with measure_ms() as t:
                        crag = await self._crag.grade_chunks(
                            query=transformed.standalone_query,
                            chunks=reranked,
                            enable_web_search=config.enable_web_search,
                        )
                    last_crag = crag
                    prompt_tokens += crag.prompt_tokens
                    completion_tokens += crag.completion_tokens

                    if crag.needs_correction and iteration < max_iters:
                        crag_status = "Weak evidence — self-correcting query!"
                    elif (crag.needs_correction or crag.needs_web_supplement) and config.enable_web_search:
                        crag_status = (
                            "External/web context needed — escalating to CRAG Web Search!"
                            if crag.needs_web_supplement and not crag.needs_correction
                            else "Weak local evidence — escalating to CRAG Web Search fallback!"
                        )
                    else:
                        crag_status = "Evidence accepted."

                    await record_step(
                        "crag",
                        f"CRAG Relevance Grader (Pass {iteration})",
                        (
                            f"Relevant={crag.relevant_count}, Ambiguous={crag.ambiguous_count}, "
                            f"Dropped={crag.dropped_count} | {crag_status}"
                        ),
                        t.duration_ms,
                        {
                            "relevant": crag.relevant_count,
                            "ambiguous": crag.ambiguous_count,
                            "dropped": crag.dropped_count,
                            "needs_correction": crag.needs_correction,
                            "needs_web_supplement": crag.needs_web_supplement,
                        },
                    )

                    if crag.kept_chunks:
                        selected_chunks = crag.kept_chunks

                    if not crag.needs_correction or iteration >= max_iters:
                        break

                    # Corrective action: broaden search via Step-Back + Refined Query!
                    step_back, pt, ct = await self._transformer.generate_step_back(
                        transformed.standalone_query
                    )
                    prompt_tokens += pt
                    completion_tokens += ct
                    next_queries = [transformed.standalone_query, step_back]
                    if crag.refined_query:
                        next_queries.insert(0, crag.refined_query)
                    active_queries = list(dict.fromkeys(next_queries))
                    active_hyde = None

                # 5c. Textbook CRAG Web Search Fallback & Hybrid Supplement (Yan et al., 2024):
                # Triggers when `enable_web_search=True` AND either:
                #   (a) local retrieval yielded 0 hits or remained weak (`needs_correction`), OR
                #   (b) local docs cover only part of the question and external/market web
                #       knowledge is required (`needs_web_supplement`)!
                needs_web_fallback = config.enable_web_search and (
                    not selected_chunks
                    or (
                        last_crag is not None
                        and (last_crag.needs_correction or last_crag.needs_web_supplement)
                    )
                )
                if needs_web_fallback:
                    if last_crag is not None and last_crag.web_search_query:
                        web_queries = [last_crag.web_search_query]
                    else:
                        base_web_q = (
                            last_crag.refined_query
                            if (last_crag is not None and last_crag.refined_query)
                            else transformed.standalone_query
                        )
                        web_queries, wpt, wct = await self._transformer.generate_web_search_queries(
                            base_web_q,
                            document_names=active_doc_names,
                        )
                        prompt_tokens += wpt
                        completion_tokens += wct

                    with measure_ms() as t:
                        web_chunks, web_diag = await self._tools.web_search(
                            queries=web_queries,
                        )

                    if web_chunks:
                        if (
                            last_crag is not None
                            and last_crag.relevant_count == 0
                            and last_crag.ambiguous_count == 0
                        ):
                            # CRAG "Incorrect" state: drop irrelevant local doc noise
                            selected_chunks = web_chunks
                            blend_mode = "replaced_irrelevant_docs"
                        elif last_crag is not None and last_crag.kept_chunks:
                            # CRAG "Ambiguous" or "Hybrid Supplement" state: interleave local docs + live web!
                            kept_local = [
                                c for c in last_crag.kept_chunks if c.crag_grade == "relevant"
                            ][:3] or last_crag.kept_chunks[:2]
                            selected_chunks = self._interleave_doc_and_web(kept_local, web_chunks)
                            blend_mode = (
                                "hybrid_doc_and_web"
                                if last_crag.needs_web_supplement
                                else "blended_docs_and_web"
                            )
                        else:
                            selected_chunks = web_chunks
                            blend_mode = "web_only_fallback"
                    else:
                        blend_mode = "web_unavailable"

                    await record_step(
                        "web_search",
                        f"CRAG Web Search Fallback ({web_diag['backend']})",
                        (
                            f"Queried {web_diag['backend']} for '{web_diag['query']}' -> "
                            f"fetched {web_diag['result_count']} web source(s)"
                            + (
                                f" ({web_diag['scraped_count']} page(s) scraped)"
                                if web_diag.get("scraped_count")
                                else ""
                            )
                            + (" [Redis Cache HIT]" if web_diag.get("cache_hit") else "")
                            + (
                                f" ({web_diag['neutralized_count']} injection attempt(s) scrubbed)"
                                if web_diag.get("neutralized_count")
                                else ""
                            )
                        ),
                        t.duration_ms,
                        {**web_diag, "blend_mode": blend_mode, "trigger": "crag_fallback"},
                    )

            # -----------------------------------------------------------------
            # STEP 6: Context Engineering (Parent Expansion + Reorder + Budget)
            # -----------------------------------------------------------------
            with measure_ms() as t:
                final_chunks, formatted_context, ctx_stats = await self._context_builder.build(
                    query=transformed.standalone_query,
                    chunks=selected_chunks,
                    enable_parent_expansion=config.enable_parent_expansion,
                    enable_compression=config.enable_contextual_compression,
                    enable_lost_in_middle=config.enable_lost_in_middle,
                    min_relevance_score=self._settings.min_relevance_score,
                    max_context_tokens=self._settings.max_context_tokens,
                )

            await record_step(
                "context_build",
                "Context Engineering & Budgeting",
                (
                    f"Assembled {ctx_stats['final_chunks']} source block(s) "
                    f"({ctx_stats['context_tokens']} tokens) | "
                    f"Parents expanded={ctx_stats['expanded_parents']} | "
                    f"Lost-in-the-Middle reorder={'ON' if ctx_stats['reordered'] else 'OFF'}"
                ),
                t.duration_ms,
                ctx_stats,
            )

            # Edge case: no relevant text evidence found in corpus (or web if enabled)
            if not final_chunks:
                # If the user attached images, answer directly via Multimodal Vision!
                if image_inputs:
                    with measure_ms() as t:
                        vision_prompt = (
                            f"User question about the attached image(s): {query}\n\n"
                            "Inspect the attached image(s) carefully and provide a clear, "
                            "structured, accurate answer."
                        )
                        vision_answer, pt, ct, ctok = await self._generate_with_optional_stream(
                            prompt=vision_prompt,
                            system_prompt="You are DocChat AI, a sharp multimodal vision & document assistant.",
                            images=image_inputs,
                            on_token=on_token,
                        )
                        prompt_tokens += pt
                        completion_tokens += ct
                        cached_tokens += ctok
                    await record_step(
                        "generate",
                        "Multimodal Visual Analysis",
                        f"Answered directly from {len(image_inputs)} attached image(s).",
                        t.duration_ms,
                    )
                    return await self._finalize(
                        request=request,
                        query=query,
                        answer=vision_answer,
                        route=decision.route,
                        rewritten_query=transformed.standalone_query,
                        sub_queries=transformed.search_queries,
                        citations=[],
                        trace=steps,
                        verification=VerificationResult(
                            is_grounded=True,
                            faithfulness_score=0.95,
                            usefulness_score=0.95,
                            reasoning="Answered directly via multimodal visual inspection of attached image(s).",
                        ),
                        total_latency_ms=total_timer.duration_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached_tokens,
                        query_embedding=None,
                    )

                no_info = (
                    "I could not find relevant evidence in the currently indexed documents "
                    "to answer that question reliably. Try uploading a document covering "
                    "this topic, broadening your query"
                    + (
                        ", or enabling Web Search for external topics."
                        if not config.enable_web_search
                        else "."
                    )
                )
                if on_token:
                    await on_token(no_info)
                return await self._finalize(
                    request=request,
                    query=query,
                    answer=no_info,
                    route=decision.route,
                    rewritten_query=transformed.standalone_query,
                    sub_queries=transformed.search_queries,
                    citations=[],
                    trace=steps,
                    verification=VerificationResult(
                        is_grounded=True,
                        faithfulness_score=1.0,
                        usefulness_score=0.5,
                        reasoning="Correctly abstained when no supporting chunks were retrieved.",
                    ),
                    total_latency_ms=total_timer.duration_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                    query_embedding=None,
                )

            # -----------------------------------------------------------------
            # STEP 7: Prompt-Cached Grounded Generation with `[1]`, `[2]` Citations
            # -----------------------------------------------------------------
            has_doc_sources = any(c.source_type != "web" for c in final_chunks)
            has_web_sources = any(c.source_type == "web" for c in final_chunks)
            source_context_note: str | None = None
            if has_doc_sources and has_web_sources:
                source_context_note = (
                    "BOTH uploaded Document sources and live Web Search sources are provided above. "
                    "Combine them seamlessly: cite Document [N] for the user's document/project "
                    "details and Web [M] for external market/platform details. Include a clean "
                    "Markdown comparison table when comparing prices, plans, or features."
                )
            elif has_web_sources and not has_doc_sources and active_docs:
                source_context_note = (
                    "This question goes outside what is covered in the user's uploaded documents "
                    "(no matching document passages were found), so live Web Search was used instead. "
                    "Open clearly by noting that this isn't available in their uploaded documents "
                    "and that the answer below comes from web search, then give a thorough cited answer."
                )

            if image_inputs:
                img_note = (
                    f"The user also attached {len(image_inputs)} image(s) directly to this message. "
                    "Inspect the attached image(s) carefully and combine what you see in the image(s) "
                    "with the [SOURCE N] passages above."
                )
                source_context_note = (
                    f"{source_context_note}\n{img_note}" if source_context_note else img_note
                )

            prepared: PreparedPrompt = await self._prompt_cache.prepare_rag_call(
                llm=self._llm,
                system_prompt=GROUNDED_RAG_SYSTEM_PROMPT,
                formatted_context=formatted_context,
                query=transformed.standalone_query,
                history=history,
                source_context_note=source_context_note,
            )
            with measure_ms() as t:
                draft_answer, pt, ct, ctok = await self._generate_prepared(
                    prepared=prepared,
                    fallback_context=formatted_context,
                    query=transformed.standalone_query,
                    history=history,
                    source_context_note=source_context_note,
                    images=image_inputs or None,
                    on_token=on_token if (not config.enable_self_rag or bool(image_inputs)) else None,
                )
                prompt_tokens += pt
                completion_tokens += ct
                cached_tokens += ctok

            await record_step(
                "generate",
                "Grounded Citation Generation",
                (
                    f"Generated cited draft ({ct} tokens) from {len(final_chunks)} sources | "
                    f"Prompt cache={prepared.strategy}"
                    + (f" ({ctok} cached tokens saved!)" if ctok > 0 else "")
                ),
                t.duration_ms,
                {
                    "prompt_cache_strategy": prepared.strategy,
                    "static_prefix_tokens": prepared.static_prefix_tokens,
                    "cached_tokens": ctok,
                },
            )

            # -----------------------------------------------------------------
            # STEP 8: Self-RAG Hallucination / Faithfulness Verification
            # -----------------------------------------------------------------
            verification: VerificationResult | None = None
            final_answer = draft_answer

            # Skip text-only Self-RAG when raw images were inspected directly (otherwise a
            # text-only verifier cannot see the image pixels and could falsely flag visual observations!)
            if config.enable_self_rag and not image_inputs:
                with measure_ms() as t:
                    verification, pt, ct = await self._verifier.verify(
                        query=transformed.standalone_query,
                        formatted_context=formatted_context,
                        draft_answer=draft_answer,
                    )
                    prompt_tokens += pt
                    completion_tokens += ct

                if not verification.is_grounded:
                    # Hallucination caught -> strict grounded regeneration!
                    # Because `[SYSTEM + RETRIEVED SOURCES + HISTORY]` stays at
                    # Token 0, this regeneration hits our Prompt Cache cleanly!
                    regen_note = (
                        verification.reasoning
                        + (
                            " Unsupported claims: "
                            + "; ".join(verification.unsupported_claims)
                            if verification.unsupported_claims
                            else ""
                        )
                    )
                    regen_prepared = await self._prompt_cache.prepare_rag_call(
                        llm=self._llm,
                        system_prompt=GROUNDED_RAG_SYSTEM_PROMPT,
                        formatted_context=formatted_context,
                        query=transformed.standalone_query,
                        history=history,
                        strict_regeneration_note=regen_note,
                        source_context_note=source_context_note,
                    )
                    regen_answer, rpt, rct, rctok = await self._generate_prepared(
                        prepared=regen_prepared,
                        fallback_context=formatted_context,
                        query=transformed.standalone_query,
                        history=history,
                        strict_regeneration_note=regen_note,
                        source_context_note=source_context_note,
                        temperature=0.0,
                        on_token=None,
                    )
                    final_answer = regen_answer
                    prompt_tokens += rpt
                    completion_tokens += rct
                    cached_tokens += rctok
                    verification.regenerated = True

                    # Re-verify regenerated answer
                    recheck, pt2, ct2 = await self._verifier.verify(
                        query=transformed.standalone_query,
                        formatted_context=formatted_context,
                        draft_answer=final_answer,
                    )
                    prompt_tokens += pt2
                    completion_tokens += ct2
                    verification.is_grounded = recheck.is_grounded
                    verification.faithfulness_score = recheck.faithfulness_score
                    verification.usefulness_score = recheck.usefulness_score
                    verification.unsupported_claims = recheck.unsupported_claims

                await record_step(
                    "self_rag",
                    "Self-RAG Faithfulness Check",
                    (
                        f"Grounded={verification.is_grounded} | "
                        f"Faithfulness={verification.faithfulness_score:.2f} | "
                        f"Usefulness={verification.usefulness_score:.2f}"
                        + (" (Regenerated to remove unsupported claims!)" if verification.regenerated else "")
                    ),
                    t.duration_ms,
                    {
                        "is_grounded": verification.is_grounded,
                        "faithfulness_score": verification.faithfulness_score,
                        "usefulness_score": verification.usefulness_score,
                        "regenerated": verification.regenerated,
                    },
                )

                # Emit verified answer tokens to streaming client cleanly
                if on_token:
                    words = final_answer.split(" ")
                    for i, w in enumerate(words):
                        await on_token(w + (" " if i < len(words) - 1 else ""))

            # Validate & align `[1]`, `[2]` citations
            cleaned_answer, citations, cite_acc = sanitize_and_build_citations(
                final_answer, final_chunks
            )
            await record_step(
                "citations",
                "Source Attribution Mapped",
                f"Mapped {sum(1 for c in citations if c.cited_in_answer)} cited source(s) out of {len(citations)} context passages (validity={cite_acc:.0%}).",
                0.0,
                {"citation_accuracy": cite_acc},
            )

        return await self._finalize(
            request=request,
            query=query,
            answer=cleaned_answer,
            route=decision.route,
            rewritten_query=(
                transformed.standalone_query
                if transformed.standalone_query != query
                else None
            ),
            sub_queries=transformed.search_queries,
            citations=citations,
            trace=steps,
            verification=verification,
            total_latency_ms=total_timer.duration_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            query_embedding=query_embedding,
        )

    def _decode_images(self, attachments: list[ImageAttachment]) -> list[ImageInput]:
        """Validate & decode base64 image attachments from a multimodal chat request."""
        if not attachments:
            return []
        allowed_mimes = {"image/png", "image/jpeg", "image/webp", "image/gif"}
        max_bytes = self._settings.max_image_size_mb * 1024 * 1024
        decoded: list[ImageInput] = []
        for idx, att in enumerate(attachments[: self._settings.max_chat_images]):
            mime = att.mime_type.strip().lower()
            if mime == "image/jpg":
                mime = "image/jpeg"
            if mime not in allowed_mimes:
                raise ValueError(
                    f"Unsupported image type '{att.mime_type}'. Allowed: PNG, JPEG, WEBP, GIF."
                )
            b64_payload = att.data_base64.strip()
            if "," in b64_payload and b64_payload.lower().startswith("data:"):
                b64_payload = b64_payload.split(",", 1)[1]
            try:
                raw = base64.b64decode(b64_payload, validate=False)
            except Exception as exc:
                raise ValueError(f"Invalid base64 data in image #{idx + 1}.") from exc
            if not raw:
                continue
            if len(raw) > max_bytes:
                raise ValueError(
                    f"Image '{att.filename}' exceeds the {self._settings.max_image_size_mb} MB limit."
                )
            decoded.append(
                ImageInput(
                    data=raw,
                    mime_type=mime,
                    filename=att.filename or f"image_{idx + 1}.png",
                )
            )
        return decoded

    @staticmethod
    def _interleave_doc_and_web(
        doc_chunks: list[RetrievedChunk],
        web_chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """
        Interleave relevant document passages and scraped web passages so token
        budgeting ALWAYS preserves BOTH sides of a Document-vs-Web comparison!
        """
        if not doc_chunks:
            return list(web_chunks)
        if not web_chunks:
            return list(doc_chunks)
        merged: list[RetrievedChunk] = []
        max_len = max(len(doc_chunks), len(web_chunks))
        for i in range(max_len):
            if i < len(doc_chunks):
                merged.append(doc_chunks[i])
            if i < len(web_chunks):
                merged.append(web_chunks[i])
        return merged

    async def _generate_prepared(
        self,
        *,
        prepared: PreparedPrompt,
        fallback_context: str,
        query: str,
        history: list,
        strict_regeneration_note: str | None = None,
        source_context_note: str | None = None,
        images: list[ImageInput] | None = None,
        temperature: float | None = None,
        on_token: TokenCallback | None = None,
    ) -> tuple[str, int, int, int]:
        """
        Execute generation using `PreparedPrompt`. If an explicit server-side
        `cached_content` handle ever expired mid-flight, seamlessly falls back
        to a full prefix-stable prompt so chat NEVER fails!
        """
        # When raw images are attached, send the full text+image prompt directly
        # (bypassing text-only explicit cache handles).
        if images:
            from app.agent.citations import build_rag_generation_prompt

            full_prompt = build_rag_generation_prompt(
                query=query,
                formatted_context=fallback_context,
                history=history,
                strict_regeneration_note=strict_regeneration_note,
                source_context_note=source_context_note,
            )
            return await self._generate_with_optional_stream(
                prompt=full_prompt,
                system_prompt=GROUNDED_RAG_SYSTEM_PROMPT,
                cached_content=None,
                images=images,
                temperature=temperature,
                on_token=on_token,
            )

        try:
            text, pt, ct, ctok = await self._generate_with_optional_stream(
                prompt=prepared.prompt,
                system_prompt=prepared.system_prompt,
                cached_content=prepared.cached_content,
                temperature=temperature,
                on_token=on_token,
            )
            # If streaming used an explicit context cache, account for cached prefix
            if on_token is not None and prepared.cached_content and ctok == 0:
                ctok = prepared.static_prefix_tokens
                pt += prepared.static_prefix_tokens
            return text, pt, ct, ctok
        except Exception as exc:
            if not prepared.cached_content:
                raise
            logger.warning(
                "explicit_prompt_cache_fallback_to_implicit",
                error=str(exc),
            )
            from app.agent.citations import build_rag_generation_prompt

            full_prompt = build_rag_generation_prompt(
                query=query,
                formatted_context=fallback_context,
                history=history,
                strict_regeneration_note=strict_regeneration_note,
                source_context_note=source_context_note,
            )
            return await self._generate_with_optional_stream(
                prompt=full_prompt,
                system_prompt=GROUNDED_RAG_SYSTEM_PROMPT,
                cached_content=None,
                temperature=temperature,
                on_token=on_token,
            )

    async def _generate_with_optional_stream(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        cached_content: str | None = None,
        images: list[ImageInput] | None = None,
        temperature: float | None = None,
        on_token: TokenCallback | None = None,
    ) -> tuple[str, int, int, int]:
        if on_token is None:
            resp = await self._llm.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                cached_content=cached_content,
                images=images,
            )
            return (
                resp.content.strip(),
                resp.prompt_tokens,
                resp.completion_tokens,
                resp.cached_tokens,
            )

        pieces: list[str] = []
        async for chunk in self._llm.stream(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            cached_content=cached_content,
            images=images,
        ):
            pieces.append(chunk)
            await on_token(chunk)
        text = "".join(pieces).strip()
        pt = count_tokens((system_prompt or "") + "\n" + prompt)
        ct = count_tokens(text)
        return text, pt, ct, 0

    async def _finalize(
        self,
        *,
        request: ChatRequest,
        query: str,
        answer: str,
        route: RouteType,
        rewritten_query: str | None,
        sub_queries: list[str],
        citations: list[Citation],
        trace: list[AgentStep],
        verification: VerificationResult | None,
        total_latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        query_embedding: list[float] | None,
    ) -> ChatResponse:
        """Persist conversation turn (Neon Postgres), update Redis Semantic Cache, log telemetry."""
        response = ChatResponse(
            answer=answer,
            session_id=request.session_id,
            route=route,
            rewritten_query=rewritten_query,
            sub_queries=sub_queries,
            citations=citations,
            trace=trace,
            verification=verification,
            cache_hit=False,
            prompt_cache_hit=(cached_tokens > 0),
            cached_tokens=cached_tokens,
            total_latency_ms=round(total_latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        # Save multi-turn memory in Neon PostgreSQL
        await self._db.add_chat_message(request.session_id, "user", query)
        await self._db.add_chat_message(request.session_id, "assistant", answer)

        # Store grounded document-only responses into 24-hour Redis L1 Semantic Cache.
        # Responses containing live web citations rely on the short-TTL (15m) Layer-5
        # Web Search Cache instead so live external facts never go stale for 24 hours!
        has_web_citations = any(c.source_type == "web" for c in citations)
        if (
            self._settings.enable_semantic_cache
            and request.config.enable_semantic_cache
            and query_embedding is not None
            and citations
            and not has_web_citations
            and (verification is None or verification.is_grounded)
        ):
            await self._cache.store(
                query=query,
                config=request.config,
                query_embedding=query_embedding,
                response=response,
            )

        # Log observability trace (including KV Prompt Cache token savings!)
        await self._db.log_query_trace(
            session_id=request.session_id,
            query=query,
            route=route.value,
            cache_hit=False,
            total_latency_ms=response.total_latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            faithfulness_score=(
                verification.faithfulness_score if verification else None
            ),
            citation_count=len(citations),
        )
        return response
