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

from app.models.schemas import ConversationMessage, DocumentRecord, RouteType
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

    @staticmethod
    def _is_simple_greeting(query: str) -> bool:
        """Detect short conversational greetings that need neither docs nor web search."""
        q = query.strip().lower()
        words = q.split()
        if len(words) > 6:
            return False
        greetings = (
            "hello",
            "hi",
            "hey",
            "thanks",
            "thank you",
            "who are you",
            "good morning",
            "good afternoon",
            "good evening",
            "help",
        )
        return any(q == g or q.startswith(f"{g} ") or q.startswith(f"{g}!") for g in greetings)

    async def route(
        self,
        *,
        query: str,
        documents: list[DocumentRecord],
        scoped_doc_ids: list[str] | None = None,
        enable_web_search: bool = False,
        mcp_servers_summary: list[str] | None = None,
        force_mcp_tools: bool = False,
        history: list[ConversationMessage] | None = None,
    ) -> RouteDecision:
        """Choose the best `RouteType` for the incoming query."""
        # Fast deterministic path when an explicit MCP trigger is active
        # (e.g., user pasted a GitHub repository URL or attached an active repo context).
        if force_mcp_tools:
            return RouteDecision(
                route=RouteType.MCP_TOOLS,
                reasoning=(
                    "Detected an active GitHub repository / MCP connector target; "
                    "routing to MCP Tools agent."
                ),
            )

        has_custom_mcp = bool(mcp_servers_summary)

        # Fast path: when no documents are indexed yet, route to MCP (if custom
        # external MCP servers exist and non-greeting), Web Search, or Direct Answer.
        if not documents:
            if has_custom_mcp and not self._is_simple_greeting(query):
                return RouteDecision(
                    route=RouteType.MCP_TOOLS,
                    reasoning=(
                        "No local documents indexed and external MCP servers are enabled; "
                        "routing to MCP Tools."
                    ),
                )
            if enable_web_search and not self._is_simple_greeting(query):
                return RouteDecision(
                    route=RouteType.WEB_SEARCH,
                    reasoning=(
                        "No documents are indexed and Web Search is enabled; "
                        "routing to live web search."
                    ),
                )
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

        web_route_option = (
            '- "web_search": User explicitly asks to search the web/internet OR asks '
            "about current/live events or external topics clearly absent from the indexed documents.\n"
            if enable_web_search
            else ""
        )

        mcp_route_option = (
            '- "mcp_tools": User explicitly asks to inspect, query, or read from one of these '
            f"connected external MCP platforms: {'; '.join(mcp_servers_summary or [])}.\n"
            if has_custom_mcp
            else ""
        )

        history_block = ""
        if history:
            recent = history[-4:]
            hist_lines = "\n".join(
                f"  {m.role.upper()}: {m.content[:220]}" for m in recent
            )
            history_block = f"Recent Conversation Context:\n{hist_lines}\n\n"

        prompt = (
            "You are the Adaptive Query Router for an Agentic RAG system.\n"
            f"Indexed Documents ({len(active_docs)}): {doc_list}\n\n"
            f"{history_block}"
            "Choose the SINGLE best route for the User Query:\n"
            '- "direct_answer": Pure greeting, thanks, or general chitchat needing NO document lookup.\n'
            '- "simple_rag": Specific factual or conceptual question answerable from retrieved passages.\n'
            '- "multi_hop_rag": Complex multi-part question requiring decomposing into sub-questions.\n'
            '- "summarize_doc": User asks to summarize a whole document or get an executive overview.\n'
            '- "compare_docs": User asks to compare/contrast multiple indexed documents.\n'
            f"{web_route_option}"
            f"{mcp_route_option}\n"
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

        # Privacy & precision guards
        if route_type == RouteType.WEB_SEARCH and not enable_web_search:
            route_type = RouteType.SIMPLE_RAG
        if route_type == RouteType.MCP_TOOLS and not has_custom_mcp:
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
