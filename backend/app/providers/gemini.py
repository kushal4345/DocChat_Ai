"""
===============================================================================
GOOGLE GEMINI LLM & EMBEDDING PROVIDERS (`google-genai` SDK + Context Caching)
===============================================================================
RAG Learning Note:
Google's Gemini stack supports THREE high-impact production RAG optimizations:

1. **Implicit + Explicit Context Prompt Caching**:
   - Implicit caching: Gemini automatically reuses KV states for matching prompt
     prefixes (made deterministic by our prefix-stable prompt ordering!).
   - Explicit caching (`client.aio.caches.create`): Pins large static document
     contexts (`>= 2048 tokens`) on Google's TPU memory with a TTL and returns
     a `cached_content` resource handle (shared via Upstash Redis across turns!).
   - Both report exact savings in `usage_metadata.cached_content_token_count`!

2. **Asymmetric `task_type` Embeddings (`gemini-embedding-001`)**:
   - `RETRIEVAL_DOCUMENT` optimizes vectors for indexed passages (and HyDE!).
   - `RETRIEVAL_QUERY` optimizes vectors for short user questions.

3. **Matryoshka Representation Learning (`output_dimensionality`)**:
   - Truncates vectors cleanly to 768 dims (saving 75% vector DB RAM vs 3072
     dims with near-zero accuracy drop), followed by L2 renormalization.
===============================================================================
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np
from google import genai
from google.genai import types

from app.core.logging import get_logger
from app.core.tokens import count_tokens
from app.providers.base import EmbeddingProvider, ImageInput, LLMProvider, LLMResponse

logger = get_logger(__name__)


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize a vector so dot product equals cosine similarity."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class GeminiLLMProvider(LLMProvider):
    """Async Google Gemini LLM backend with Explicit + Implicit Prompt Caching."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        default_temperature: float = 0.1,
        default_max_tokens: int = 2048,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    async def create_context_cache(
        self,
        *,
        system_prompt: str,
        static_context: str,
        ttl_seconds: int = 3600,
    ) -> str | None:
        """
        Pin a static `[system_prompt + retrieved_sources]` prefix into Gemini's
        server-side Explicit Context Cache. Returns the `cachedContents/...`
        handle, or `None` if unsupported / below minimum token threshold.
        """
        try:
            cache = await self._client.aio.caches.create(
                model=self._model,
                config=types.CreateCachedContentConfig(
                    system_instruction=system_prompt,
                    contents=static_context,
                    ttl=f"{max(300, ttl_seconds)}s",
                ),
            )
            handle = getattr(cache, "name", None)
            if handle:
                logger.info(
                    "gemini_explicit_context_cache_created",
                    model=self._model,
                    ttl_seconds=ttl_seconds,
                    handle=handle,
                )
            return handle
        except Exception as exc:
            # Explicit caching requires a model-dependent minimum token count
            # (typically 1024-4096 tokens). Failing gracefully to implicit KV
            # prefix caching guarantees chat stays fast and resilient!
            logger.debug(
                "gemini_explicit_context_cache_skipped",
                model=self._model,
                reason=str(exc),
            )
            return None

    @staticmethod
    def _build_contents(prompt: str, images: list[ImageInput] | None) -> str | list:
        if not images:
            return prompt
        parts: list = [prompt]
        for img in images:
            parts.append(types.Part.from_bytes(data=img.data, mime_type=img.mime_type))
        return parts

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        cached_content: str | None = None,
        images: list[ImageInput] | None = None,
    ) -> LLMResponse:
        # Gemini forbids passing `system_instruction` alongside `cached_content`
        # because the system instruction is already embedded inside the cache!
        config_kwargs: dict = {
            "temperature": self._default_temperature if temperature is None else temperature,
            "max_output_tokens": self._default_max_tokens if max_tokens is None else max_tokens,
            "response_mime_type": "application/json" if json_mode else "text/plain",
        }
        if cached_content and not images:
            config_kwargs["cached_content"] = cached_content
        elif system_prompt:
            config_kwargs["system_instruction"] = system_prompt

        config = types.GenerateContentConfig(**config_kwargs)
        contents = self._build_contents(prompt, images)

        # Retry briefly on transient rate-limit / network errors
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                text = response.text or ""
                usage = getattr(response, "usage_metadata", None)
                prompt_tokens = (
                    getattr(usage, "prompt_token_count", None) or count_tokens(prompt)
                )
                completion_tokens = (
                    getattr(usage, "candidates_token_count", None) or count_tokens(text)
                )
                cached_tokens = getattr(usage, "cached_content_token_count", None) or 0
                return LLMResponse(
                    content=text,
                    prompt_tokens=int(prompt_tokens),
                    completion_tokens=int(completion_tokens),
                    cached_tokens=int(cached_tokens),
                    model=self._model,
                )
            except Exception as exc:  # pragma: no cover - live API error handling
                last_err = exc
                wait_s = 0.8 * (2**attempt)
                logger.warning(
                    "gemini_generate_retry",
                    attempt=attempt + 1,
                    wait_s=wait_s,
                    error=str(exc),
                )
                await asyncio.sleep(wait_s)
        raise RuntimeError(f"Gemini generation failed after 3 attempts: {last_err}")

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cached_content: str | None = None,
        images: list[ImageInput] | None = None,
    ) -> AsyncIterator[str]:
        config_kwargs: dict = {
            "temperature": self._default_temperature if temperature is None else temperature,
            "max_output_tokens": self._default_max_tokens if max_tokens is None else max_tokens,
        }
        if cached_content and not images:
            config_kwargs["cached_content"] = cached_content
        elif system_prompt:
            config_kwargs["system_instruction"] = system_prompt

        config = types.GenerateContentConfig(**config_kwargs)
        contents = self._build_contents(prompt, images)
        stream = await self._client.aio.models.generate_content_stream(
            model=self._model,
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Async Google Gemini Embedding backend with asymmetric task types & batching."""

    BATCH_SIZE = 64

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dimension = dimension

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def dimension(self) -> int:
        return self._dimension

    async def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i : i + self.BATCH_SIZE]
            config = types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self._dimension,
            )
            result = await self._client.aio.models.embed_content(
                model=self._model,
                contents=batch,
                config=config,
            )
            for emb in result.embeddings:
                vectors.append(_l2_normalize(list(emb.values)))
        return vectors

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return await self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self._embed_batch([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]
