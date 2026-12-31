"""
===============================================================================
PRE-RETRIEVAL QUERY TRANSFORMATIONS
===============================================================================
RAG Learning Note:
Users rarely type ideal search queries. They ask follow-ups with pronouns
("What are its tradeoffs?"), use different vocabulary from the author, or ask
compound multi-hop questions. Query Transformation upgrades the raw user prompt
*before* hitting the vector and BM25 indices:

1. CONVERSATIONAL REWRITING (Coreference Resolution):
   Combines recent chat turns + current question into a self-contained query.
   Example: History="Explain RRF" + User="What constant k does it use?"
         -> "What smoothing constant k does Reciprocal Rank Fusion (RRF) use?"

2. MULTI-QUERY EXPANSION:
   Generates 3 semantically diverse phrasings of the question so we retrieve
   the union of relevant passages across different terminology.

3. HyDE (Hypothetical Document Embeddings — Gao et al., 2022):
   Questions and answers live in slightly different regions of embedding space.
   HyDE asks the LLM to write a short *hypothetical* answer passage, then embeds
   that document-like passage for dense search! (BM25 still uses the real query
   so exact user keywords aren't diluted.)

4. MULTI-HOP QUERY DECOMPOSITION:
   Splits complex multi-part questions into 2-3 atomic sub-questions that can
   each be retrieved independently and synthesized together.

5. STEP-BACK PROMPTING (Zheng et al., 2023):
   Creates a slightly broader conceptual question to fetch foundational
   principles alongside fine-grained details.
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.models.schemas import ConversationMessage
from app.providers.base import LLMProvider


@dataclass
class TransformedQuery:
    """Output bundle produced by the Query Transformation stage."""

    original_query: str
    standalone_query: str
    search_queries: list[str] = field(default_factory=list)
    hyde_passage: str | None = None
    step_back_query: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class QueryTransformer:
    """Implements Rewrite, Multi-Query, HyDE, Decomposition, and Step-Back."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def rewrite_with_history(
        self,
        query: str,
        history: list[ConversationMessage],
    ) -> tuple[str, int, int]:
        """Rewrite a follow-up question into a standalone query using chat history."""
        if not history:
            return query, 0, 0

        recent = history[-6:]
        history_text = "\n".join(
            f"{m.role.upper()}: {m.content[:350]}" for m in recent
        )
        prompt = (
            "You are a search query contextualizer for a RAG system.\n"
            "Given the recent conversation history and the user's latest question, "
            "rewrite the latest question so it is completely self-contained and "
            "understandable without the history. Do NOT answer the question. "
            "If the question is already standalone, return it unchanged.\n\n"
            f"Conversation History:\n{history_text}\n\n"
            f"Latest User Query: {query}\n\n"
            'Return JSON strictly in this format: {"rewritten_query": "..."}'
        )
        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=200,
            fallback={"rewritten_query": query},
        )
        rewritten = str(data.get("rewritten_query") or query).strip()
        return rewritten or query, resp.prompt_tokens, resp.completion_tokens

    async def generate_multi_queries(
        self, query: str, count: int = 3
    ) -> tuple[list[str], int, int]:
        """Generate multiple complementary search phrasings to boost recall."""
        prompt = (
            f"Generate {count} distinct search queries to retrieve comprehensive "
            "evidence from technical documents for the user's question. Vary "
            "terminology, synonyms, and specificity.\n\n"
            f"User Query: {query}\n\n"
            'Return JSON strictly as: {"queries": ["query 1", "query 2", "query 3"]}'
        )
        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.3,
            max_tokens=300,
            fallback={"queries": [query]},
        )
        raw = data.get("queries", [])
        queries = [str(q).strip() for q in raw if isinstance(q, str) and q.strip()]
        # Always include the standalone original query first
        merged = list(dict.fromkeys([query, *queries]))[: count + 1]
        return merged, resp.prompt_tokens, resp.completion_tokens

    async def decompose_query(
        self, query: str, max_sub_queries: int = 3
    ) -> tuple[list[str], int, int]:
        """Decompose a multi-hop or compound question into atomic sub-questions."""
        prompt = (
            f"Break down the following complex question into at most {max_sub_queries} "
            "focused, independent sub-questions needed to gather all required facts.\n\n"
            f"Complex Query: {query}\n\n"
            'Return JSON strictly as: {"sub_queries": ["sub-question 1", "sub-question 2"]}'
        )
        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=300,
            fallback={"sub_queries": [query]},
        )
        raw = data.get("sub_queries") or data.get("queries") or [query]
        subs = [str(q).strip() for q in raw if isinstance(q, str) and q.strip()]
        merged = list(dict.fromkeys(subs or [query]))[:max_sub_queries]
        return merged, resp.prompt_tokens, resp.completion_tokens

    async def generate_hyde_passage(self, query: str) -> tuple[str, int, int]:
        """
        HyDE (Hypothetical Document Embeddings):
        Draft a short 1-paragraph hypothetical textbook passage answering the
        question. Embedding this document-style text aligns much more closely
        with real indexed chunks than embedding a short interrogative question!
        """
        prompt = (
            "Write a concise, factual, encyclopedic hypothetical passage (3-4 sentences) "
            "that would appear in a technical document answering the following question. "
            "Use precise domain terminology. This passage will be embedded for HyDE retrieval.\n\n"
            f"Question: {query}"
        )
        resp = await self._llm.generate(prompt, temperature=0.2, max_tokens=220)
        return resp.content.strip(), resp.prompt_tokens, resp.completion_tokens

    async def generate_step_back(self, query: str) -> tuple[str, int, int]:
        """Generate a broader high-level conceptual query (Step-Back Prompting)."""
        prompt = (
            "Generate ONE broader, higher-level conceptual question whose answer "
            "provides foundational context for the user's specific question.\n\n"
            f"Specific Query: {query}\n\n"
            'Return JSON strictly as: {"step_back_query": "..."}'
        )
        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=150,
            fallback={"step_back_query": query},
        )
        sb = str(data.get("step_back_query") or query).strip()
        return sb or query, resp.prompt_tokens, resp.completion_tokens

    async def generate_web_search_queries(
        self,
        query: str,
        *,
        document_names: list[str] | None = None,
    ) -> tuple[list[str], int, int]:
        """
        Convert a user question into 1-2 clean, high-signal PUBLIC web search
        queries (stripping private internal document/project names so DuckDuckGo/
        Tavily returns rich external facts like competitor pricing & benchmarks!).
        """
        doc_hint = (
            f"Private user document filenames (do NOT search the web for these internal filenames "
            f"or private project codenames unless the user specifically asks about a public entity): "
            f"{', '.join(document_names[:6])}\n"
            if document_names
            else ""
        )
        prompt = (
            "You are a Web Search Query Optimizer for a ChatGPT-style research assistant.\n"
            "Given the user's question, write 1 to 2 concise, high-signal public web search "
            "queries to fetch accurate external information (such as competitor pricing, "
            "market alternatives, benchmarks, specifications, or recent news).\n"
            "- Strip private/internal project names or personal document numbers from the web query "
            "so search engines return real public pages.\n"
            "- Keep each search query concise (4-10 words).\n"
            f"{doc_hint}\n"
            f"User Question: {query}\n\n"
            'Return JSON strictly as: {"web_queries": ["focused public search query 1", "optional query 2"]}'
        )
        data, resp = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=200,
            fallback={"web_queries": [query]},
        )
        raw = data.get("web_queries") or data.get("queries") or [query]
        cleaned = [str(q).strip() for q in raw if isinstance(q, str) and q.strip()]
        deduped = list(dict.fromkeys(cleaned))[:2] or [query]
        return deduped, resp.prompt_tokens, resp.completion_tokens

    async def transform(
        self,
        *,
        query: str,
        history: list[ConversationMessage],
        enable_rewrite: bool = True,
        enable_multi_query: bool = False,
        enable_hyde: bool = False,
        decompose: bool = False,
    ) -> TransformedQuery:
        """Run the enabled query transformations and collect token accounting."""
        p_tok = 0
        c_tok = 0

        standalone = query
        if enable_rewrite and history:
            standalone, pt, ct = await self.rewrite_with_history(query, history)
            p_tok += pt
            c_tok += ct

        search_queries = [standalone]
        if decompose:
            subs, pt, ct = await self.decompose_query(standalone)
            p_tok += pt
            c_tok += ct
            search_queries = list(dict.fromkeys([standalone, *subs]))
        elif enable_multi_query:
            expanded, pt, ct = await self.generate_multi_queries(standalone)
            p_tok += pt
            c_tok += ct
            search_queries = expanded

        hyde_passage: str | None = None
        if enable_hyde:
            hyde_passage, pt, ct = await self.generate_hyde_passage(standalone)
            p_tok += pt
            c_tok += ct

        return TransformedQuery(
            original_query=query,
            standalone_query=standalone,
            search_queries=search_queries,
            hyde_passage=hyde_passage,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )
