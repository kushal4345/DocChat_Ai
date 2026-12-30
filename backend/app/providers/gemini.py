"""
===============================================================================
GOOGLE GEMINI LLM & EMBEDDING PROVIDERS (`google-genai` SDK)
===============================================================================
RAG Learning Note:
Google's Gemini embedding models (`gemini-embedding-001`) support two critical
production RAG features:
1. Asymmetric `task_type`:
   - `RETRIEVAL_DOCUMENT` optimizes vectors for passages stored in the index.
   - `RETRIEVAL_QUERY` optimizes vectors for short user questions.
   Using asymmetric task types noticeably boosts semantic recall compared to
   symmetric embeddings!
2. Matryoshka Representation Learning (`output_dimensionality`):
   Allows truncating vectors cleanly to 768 dims (saving 75% vector DB RAM vs
   3072 dims with almost zero loss in retrieval accuracy) followed by L2
   renormalization.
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
from app.providers.base import EmbeddingProvider, LLMProvider, LLMResponse

logger = get_logger(__name__)


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize a vector so dot product equals cosine similarity."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class GeminiLLMProvider(LLMProvider):
    """Async Google Gemini LLM backend using the official `google-genai` SDK."""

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

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._default_temperature if temperature is None else temperature,
            max_output_tokens=self._default_max_tokens if max_tokens is None else max_tokens,
            response_mime_type="application/json" if json_mode else "text/plain",
        )

        # Retry briefly on transient rate-limit / network errors
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                response = await self._client.aio.models.generate_content(
                    model=self._model,
                    contents=prompt,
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
                return LLMResponse(
                    content=text,
                    prompt_tokens=int(prompt_tokens),
                    completion_tokens=int(completion_tokens),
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
    ) -> AsyncIterator[str]:
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._default_temperature if temperature is None else temperature,
            max_output_tokens=self._default_max_tokens if max_tokens is None else max_tokens,
        )
        stream = await self._client.aio.models.generate_content_stream(
            model=self._model,
            contents=prompt,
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
