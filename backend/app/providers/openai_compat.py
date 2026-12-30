"""
===============================================================================
OPENAI-COMPATIBLE LLM & EMBEDDING PROVIDERS (OpenAI / Ollama / Groq / vLLM)
===============================================================================
Production Engineering Note:
Because Ollama, Groq, Together, OpenRouter, and vLLM all implement the OpenAI
Chat Completions & Embeddings HTTP specification, this single provider module
unlocks BOTH commercial cloud models AND 100% private on-premise LLMs just by
changing `OPENAI_BASE_URL` / `OLLAMA_BASE_URL`!
===============================================================================
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np
from openai import AsyncOpenAI

from app.core.tokens import count_tokens
from app.providers.base import EmbeddingProvider, LLMProvider, LLMResponse


def _l2_normalize(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


class OpenAICompatLLMProvider(LLMProvider):
    """Async OpenAI / Ollama / OpenAI-compatible Chat Completion provider."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        provider_label: str = "openai",
        default_temperature: float = 0.1,
        default_max_tokens: int = 2048,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._provider_label = provider_label
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens

    @property
    def provider_name(self) -> str:
        return self._provider_label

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
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": self._default_temperature if temperature is None else temperature,
            "max_tokens": self._default_max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = await self._client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            content=content,
            prompt_tokens=usage.prompt_tokens if usage else count_tokens(prompt),
            completion_tokens=usage.completion_tokens if usage else count_tokens(content),
            model=self._model,
        )

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._default_temperature if temperature is None else temperature,
            max_tokens=self._default_max_tokens if max_tokens is None else max_tokens,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta


class OpenAICompatEmbeddingProvider(EmbeddingProvider):
    """Async OpenAI / Ollama-compatible dense embedding provider."""

    BATCH_SIZE = 64

    def __init__(
        self,
        api_key: str,
        model: str,
        dimension: int = 768,
        base_url: str | None = None,
        provider_label: str = "openai",
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._dimension = dimension
        self._provider_label = provider_label

    @property
    def provider_name(self) -> str:
        return self._provider_label

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i : i + self.BATCH_SIZE]
            kwargs: dict = {"model": self._model, "input": batch}
            # OpenAI v3 embedding models support Matryoshka `dimensions` reduction
            if "text-embedding-3" in self._model:
                kwargs["dimensions"] = self._dimension
            resp = await self._client.embeddings.create(**kwargs)
            for item in resp.data:
                vec = item.embedding[: self._dimension]
                if len(vec) < self._dimension:
                    vec = vec + [0.0] * (self._dimension - len(vec))
                vectors.append(_l2_normalize(vec))
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        return (await self.embed_texts([query]))[0]
