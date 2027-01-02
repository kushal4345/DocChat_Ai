"""
===============================================================================
AGENTIC RAG TOOLBELT
===============================================================================
RAG Learning Note:
What separates *Agentic RAG* from naive RAG?
In naive RAG, there is only one hardcoded action: embed query -> top-K -> LLM.
In Agentic RAG, the orchestrator has a **Toolbelt** of specialized retrieval
and document-inspection tools it invokes depending on the routed plan:

1. `list_documents`        : Inspect indexed files, pages, and chunk counts
2. `hybrid_search`         : Run Hybrid (Dense + BM25 + RRF) + Rerank + MMR
3. `read_document_section` : Directly read contiguous parent sections of a doc
4. `compare_documents`     : Retrieve balanced evidence from EVERY active doc
                             so one long document doesn't drown out another!
5. `summarize_document`    : Invoke the hierarchical Long-Document Summarizer
6. `web_search`            : Opt-in CRAG live web search with Redis caching &
                             prompt-injection sanitization
===============================================================================
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.models.schemas import (
    DocumentRecord,
    ParentChunk,
    RetrievalConfig,
    RetrievedChunk,
    SummarizationMode,
    SummarizeResponse,
)
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import RerankerService
from app.retrieval.web_search import WebSearchService, extract_urls_from_text
from app.storage.relational_base import RelationalStore
from app.summarization.engine import SummarizationEngine


class AgentToolbelt:
    """Typed suite of retrieval & document tools invoked by the Agentic Orchestrator."""

    def __init__(
        self,
        *,
        db_store: RelationalStore,
        hybrid_retriever: HybridRetriever,
        reranker: RerankerService,
        summarizer: SummarizationEngine,
        web_search_service: WebSearchService | None = None,
    ) -> None:
        self._db = db_store
        self._retriever = hybrid_retriever
        self._reranker = reranker
        self._summarizer = summarizer
        self._web_search = web_search_service

    async def list_documents(
        self, *, owner_id: str | None = None
    ) -> list[DocumentRecord]:
        """Tool 1: List indexed documents (scoped to `owner_id` when authenticated)."""
        return await self._db.list_documents(owner_id=owner_id)

    async def hybrid_search_and_rerank(
        self,
        *,
        standalone_query: str,
        search_queries: list[str],
        config: RetrievalConfig,
        hyde_passage: str | None = None,
        precomputed_embeddings: dict[str, list[float]] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any], dict[str, Any]]:
        """Tool 2: Execute Hybrid Search (Dense + BM25 + RRF) followed by Rerank + MMR."""
        fused, search_diag = await self._retriever.retrieve(
            queries=search_queries,
            config=config,
            hyde_passage=hyde_passage,
            precomputed_embeddings=precomputed_embeddings,
        )
        reranked, rerank_diag = await self._reranker.rerank(
            query=standalone_query,
            chunks=fused,
            backend=config.reranker_backend,
            top_k=config.rerank_top_k,
            enable_mmr=config.enable_mmr,
            mmr_lambda=config.mmr_lambda,
        )
        return reranked, search_diag, rerank_diag

    async def read_document_sections(
        self, doc_id: str, max_sections: int = 4
    ) -> list[ParentChunk]:
        """Tool 3: Read ordered parent sections directly from a specific document."""
        parents = await self._db.get_document_parent_chunks(doc_id)
        return parents[:max_sections]

    async def compare_documents_retrieval(
        self,
        *,
        query: str,
        documents: list[DocumentRecord],
        config: RetrievalConfig,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """
        Tool 4: Balanced Cross-Document Retrieval.
        Instead of searching all documents in one pool (where Document A might
        grab all 5 slots), this runs scoped Hybrid Search + Rerank independently
        against EACH document in parallel and interleaves their top passages!
        """
        target_docs = documents[:4]
        per_doc_k = max(2, config.rerank_top_k // max(1, len(target_docs)))

        async def _search_one(doc: DocumentRecord) -> list[RetrievedChunk]:
            scoped_cfg = config.model_copy(
                update={"doc_ids": [doc.doc_id], "rerank_top_k": per_doc_k}
            )
            chunks, _, _ = await self.hybrid_search_and_rerank(
                standalone_query=query,
                search_queries=[query],
                config=scoped_cfg,
            )
            return chunks

        per_doc_results = await asyncio.gather(*(_search_one(d) for d in target_docs))

        # Round-robin interleave so every document is fairly represented in context
        interleaved: list[RetrievedChunk] = []
        max_len = max((len(lst) for lst in per_doc_results), default=0)
        for i in range(max_len):
            for lst in per_doc_results:
                if i < len(lst):
                    interleaved.append(lst[i])

        return interleaved[: max(config.rerank_top_k, len(target_docs) * 2)], {
            "documents_compared": [d.filename for d in target_docs],
            "chunks_collected": len(interleaved),
        }

    async def summarize_document(
        self,
        *,
        doc_id: str,
        focus_query: str | None = None,
    ) -> SummarizeResponse:
        """Tool 5: Delegate whole-document summarization to the SummarizationEngine."""
        mode = (
            SummarizationMode.QUERY_FOCUSED
            if focus_query
            else SummarizationMode.MAP_REDUCE
        )
        return await self._summarizer.summarize(
            doc_id=doc_id,
            mode=mode,
            focus_query=focus_query,
        )

    async def web_search(
        self,
        *,
        query: str | None = None,
        queries: list[str] | None = None,
        max_results: int | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Tool 6: Execute cached, scraped, sanitized live web search."""
        if self._web_search is None:
            return [], {
                "backend": "disabled",
                "query": query or "",
                "result_count": 0,
                "scraped_count": 0,
                "cache_hit": False,
                "neutralized_count": 0,
                "domains": [],
            }
        if queries:
            return await self._web_search.search_many(queries=queries, max_results=max_results)
        return await self._web_search.search(query=query or "", max_results=max_results)

    async def extract_urls_from_documents(
        self,
        documents: list[DocumentRecord],
        *,
        max_urls: int = 8,
    ) -> list[str]:
        """Tool 7a: Scan parent chunks of active documents to uncover all clickable/embedded URLs."""
        urls: list[str] = []
        seen: set[str] = set()
        for doc in documents[:4]:
            parents = await self._db.get_document_parent_chunks(doc.doc_id)
            for p in parents[:12]:
                for u in extract_urls_from_text(p.text, max_urls=max_urls):
                    if u not in seen:
                        seen.add(u)
                        urls.append(u)
                        if len(urls) >= max_urls:
                            return urls
        return urls

    async def scrape_urls(
        self,
        urls: list[str],
        *,
        query: str = "",
        max_urls: int = 6,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Tool 7b: Visit & scrape live URLs (portfolio, deployed apps, GitHub, socials) safely."""
        if self._web_search is None:
            return [], {
                "backend": "disabled",
                "urls_requested": 0,
                "scraped_count": 0,
                "failed_urls": [],
                "domains": [],
                "cache_hit": False,
                "neutralized_count": 0,
            }
        return await self._web_search.scrape_urls(urls, query=query, max_urls=max_urls)
