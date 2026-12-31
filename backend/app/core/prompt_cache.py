"""
===============================================================================
PROMPT CACHING MANAGER (Implicit KV-Prefix Optimization + Explicit Context Cache)
===============================================================================
RAG Learning Note — How LLM Prompt Caching Actually Works Under the Hood:
During Transformer prefill, the LLM computes Key/Value (KV) attention matrices
for every input token from Token 0 up to Token N. **Prompt Caching** stores
that prefix KV state on the inference server so subsequent calls sharing the
EXACT same leading tokens skip recomputing attention for those tokens!

That cuts:
  - **Input token cost by 50%–90%** (Gemini, OpenAI, Groq, Anthropic)
  - **Time-To-First-Token (TTFT) by 40%–80%** on long document contexts!

There are TWO complementary Prompt Caching layers engineered here:

1. **Implicit KV-Prefix Caching (Works on Gemini, OpenAI, Groq, vLLM)**:
   - Rule #1: Put ALL static / slowly changing content FIRST, and volatile
     per-turn content LAST!
     ```
     [STATIC SYSTEM INSTRUCTIONS]         <-- Token 0..K   (100% cacheable)
     [RETRIEVED SOURCES BLOCK]            <-- Token K..M   (cacheable across
                                              follow-ups, Self-RAG retries,
                                              and multi-user doc queries!)
     [DYNAMIC RECENT CONVERSATION]        <-- Token M..P   (changes per turn)
     [DYNAMIC SELF-RAG FEEDBACK + QUERY]  <-- Token P..End (always last!)
     ```
   - Notice: if you put `RECENT CONVERSATION` BEFORE `RETRIEVED SOURCES`,
     every new turn shifts the token positions of `RETRIEVED SOURCES` and
     causes a 100% KV cache MISS! Keeping sources BEFORE history makes
     follow-ups and Self-RAG regenerations hit the KV cache automatically!

2. **Explicit Server-Side Context Caching (Gemini `cachedContents` + Upstash Redis)**:
   - When the static `[SYSTEM + SOURCES]` block exceeds `prompt_cache_min_tokens`
     (default 2048 tokens) on Gemini, we create an explicit server-side KV cache
     handle (`cachedContents/...`) and share that handle across all workers via
     Upstash Redis (`docchat:pcache:{model}:{sha256}`)!
   - Subsequent queries touching those same sources send ONLY the tiny dynamic
     suffix (~50 tokens) plus `cached_content=<handle>`!
===============================================================================
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.agent.citations import build_rag_dynamic_suffix, build_rag_generation_prompt
from app.core.tokens import count_tokens
from app.models.schemas import ConversationMessage
from app.providers.base import LLMProvider
from app.storage.redis_store import RedisCacheStore


@dataclass
class PreparedPrompt:
    """Result of PromptCacheManager preparation for a generation call."""

    prompt: str
    system_prompt: str | None
    cached_content: str | None
    strategy: str  # "disabled" | "implicit_kv_prefix" | "explicit_cache_hit" | "explicit_cache_created"
    static_prefix_tokens: int
    prefix_hash: str


class PromptCacheManager:
    """Coordinates Prefix-Stable Implicit Caching + Redis-shared Explicit Context Caches."""

    def __init__(
        self,
        *,
        redis_store: RedisCacheStore,
        enabled: bool = True,
        min_explicit_tokens: int = 2048,
        ttl_seconds: int = 3600,
    ) -> None:
        self._redis = redis_store
        self._enabled = enabled
        self._min_tokens = min_explicit_tokens
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def compute_prefix_hash(system_prompt: str, static_context: str) -> str:
        """Deterministic SHA-256 hash identifying an immutable `[system + sources]` prefix."""
        h = hashlib.sha256()
        h.update(system_prompt.encode("utf-8"))
        h.update(b"\n---DOCCHAT-PREFIX-SEP---\n")
        h.update(static_context.encode("utf-8"))
        return h.hexdigest()[:24]

    async def prepare_rag_call(
        self,
        *,
        llm: LLMProvider,
        system_prompt: str,
        formatted_context: str,
        query: str,
        history: list[ConversationMessage],
        strict_regeneration_note: str | None = None,
        source_context_note: str | None = None,
    ) -> PreparedPrompt:
        """
        Assemble a KV-cache-optimal RAG prompt and optionally bind an explicit
        server-side context cache handle stored in Upstash Redis.
        """
        static_block = f"=== RETRIEVED SOURCES ===\n{formatted_context}"
        prefix_hash = self.compute_prefix_hash(system_prompt, static_block)
        static_tokens = count_tokens(system_prompt) + count_tokens(static_block)

        full_prompt = build_rag_generation_prompt(
            query=query,
            formatted_context=formatted_context,
            history=history,
            strict_regeneration_note=strict_regeneration_note,
            source_context_note=source_context_note,
        )

        if not self._enabled:
            return PreparedPrompt(
                prompt=full_prompt,
                system_prompt=system_prompt,
                cached_content=None,
                strategy="disabled",
                static_prefix_tokens=static_tokens,
                prefix_hash=prefix_hash,
            )

        # Explicit Context Caching (Gemini) activates when the static prefix is
        # large enough to beat the provider's minimum cacheable token threshold.
        if llm.provider_name == "gemini" and static_tokens >= self._min_tokens:
            existing_handle = await self._redis.get_prompt_cache_handle(
                llm.model_name, prefix_hash
            )
            if existing_handle:
                dynamic_tail = build_rag_dynamic_suffix(
                    query=query,
                    history=history,
                    strict_regeneration_note=strict_regeneration_note,
                    source_context_note=source_context_note,
                )
                return PreparedPrompt(
                    prompt=dynamic_tail,
                    system_prompt=None,
                    cached_content=existing_handle,
                    strategy="explicit_cache_hit",
                    static_prefix_tokens=static_tokens,
                    prefix_hash=prefix_hash,
                )

            created_handle = await llm.create_context_cache(
                system_prompt=system_prompt,
                static_context=static_block,
                ttl_seconds=self._ttl_seconds,
            )
            if created_handle:
                await self._redis.set_prompt_cache_handle(
                    model=llm.model_name,
                    prefix_hash=prefix_hash,
                    handle=created_handle,
                    ttl_seconds=self._ttl_seconds,
                )
                dynamic_tail = build_rag_dynamic_suffix(
                    query=query,
                    history=history,
                    strict_regeneration_note=strict_regeneration_note,
                    source_context_note=source_context_note,
                )
                return PreparedPrompt(
                    prompt=dynamic_tail,
                    system_prompt=None,
                    cached_content=created_handle,
                    strategy="explicit_cache_created",
                    static_prefix_tokens=static_tokens,
                    prefix_hash=prefix_hash,
                )

        # Default (Gemini < min_tokens, OpenAI, Groq, Ollama, Mock):
        # Prefix-stable layout triggers automatic Implicit KV Prefix Caching!
        return PreparedPrompt(
            prompt=full_prompt,
            system_prompt=system_prompt,
            cached_content=None,
            strategy="implicit_kv_prefix",
            static_prefix_tokens=static_tokens,
            prefix_hash=prefix_hash,
        )
