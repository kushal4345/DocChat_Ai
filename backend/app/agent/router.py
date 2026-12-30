"""
===============================================================================
ADAPTIVE QUERY ROUTER (Agentic RAG Entry Decision)
===============================================================================
RAG Learning Note:
Not every user prompt should follow the same fixed pipeline!
- "Hey, who are you?" -> Retrieval wastes money & injects irrelevant docs!
- "Summarize the entire handbook" -> Top-5 vector search misses 90% of the doc!
  It should route to the Map-Reduce Summarization Engine!
- "Compare Map-Reduce vs Iterative Refine and explain how CRAG verifies claims" ->
  Needs Multi-Hop Query Decomposition or Cross-Document Comparison!
- "What value of k does RRF use?" -> Crisp Single-Hop Hybrid RAG!

Adaptive Routing inspects the user's query + available document catalog and
selects the optimal execution strategy dynamically.
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

from app.models.schemas import DocumentRecord, RouteType
from app.providers.base import LLMProvider


@dataclass
class RouteDecision:
    """Output of the Adaptive Query Router."""

    route: RouteType
    reasoning: str
    target_doc_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QueryRouter:
    """Classifies user intent into the optimal Agentic RAG execution path."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def _match_target_doc(
        self, query: str, documents: list[DocumentRecord]
    ) -> str | None:
        """Detect if the user explicitly named one of the uploaded documents."""
        q_lower = query.lower()
        for doc in documents:
            stem = doc.filename.lower().rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
            if doc.filename.lower() in q_lower or (len(stem) >= 4 and stem in q_lower):
                return doc.doc_id
        return documents[0].doc_id if len(documents) == 1 else None

    async def route(
        self,
        *,
        query: str,
        documents: list[DocumentRecord],
        scoped_doc_ids: list[str] | None = None,
    ) -> RouteDecision:
        """Choose the best `RouteType` for the incoming query."""
        # Fast path: if no documents are indexed yet, answer conversationally
        if not documents:
            return RouteDecision(
                route=RouteType.DIRECT_ANSWER,
                reasoning="No documents are indexed yet; answering directly.",
            )

        active_docs = (
            [d for d in documents if d.doc_id in set(scoped_doc_ids)]
            if scoped_doc_ids
            else documents
        )
        if not active_docs:
            active_docs = documents

        doc_list = ", ".join(
            f"{d.filename} ({d.page_count} sections, {d.total_tokens} tokens)"
            for d in active_docs[:8]
        )

        prompt = (
            "You are the Adaptive Query Router for an Agentic RAG system.\n"
            f"Indexed Documents ({len(active_docs)}): {doc_list}\n\n"
            "Choose the SINGLE best route for the User Query:\n"
            '- "direct_answer": Pure greeting, thanks, or general chitchat needing NO document lookup.\n'
            '- "simple_rag": Specific factual or conceptual question answerable from retrieved passages.\n'
            '- "multi_hop_rag": Complex multi-part question requiring decomposing into sub-questions.\n'
            '- "summarize_doc": User asks to summarize a whole document or get an executive overview.\n'
            '- "compare_docs": User asks to compare/contrast multiple documents or distinct approaches.\n\n'
            f"User Query: {query}\n\n"
            'Return JSON strictly as: {"route": "simple_rag", "reasoning": "one brief sentence"}'
        )

        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=180,
            fallback={"route": "simple_rag", "reasoning": "Defaulting to Hybrid RAG."},
        )

        raw_route = str(data.get("route") or "simple_rag").strip().lower()
        try:
            route_type = RouteType(raw_route)
        except ValueError:
            route_type = RouteType.SIMPLE_RAG

        # Only use COMPARE_DOCS when comparing across >=2 docs; otherwise MULTI_HOP_RAG handles single-doc comparisons cleanly
        if route_type == RouteType.COMPARE_DOCS and len(active_docs) < 2:
            route_type = RouteType.MULTI_HOP_RAG

        target_doc_id = self._match_target_doc(query, active_docs)
        if route_type == RouteType.SUMMARIZE_DOC and target_doc_id is None:
            target_doc_id = active_docs[0].doc_id

        reasoning = str(data.get("reasoning") or f"Routed to {route_type.value}.").strip()
        return RouteDecision(
            route=route_type,
            reasoning=reasoning,
            target_doc_id=target_doc_id,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )
