"""
===============================================================================
ABSTRACT AI PROVIDER INTERFACES (LLM + Embeddings + Prompt Caching Support)
===============================================================================
Production Engineering Note:
Never couple your RAG pipeline directly to a single vendor SDK (e.g. OpenAI or
Gemini). Vendor APIs change, pricing shifts, and enterprise users often want
to swap between Gemini, Groq, OpenAI, and self-hosted Ollama without touching
a single line of retrieval or agentic code.

These two tiny abstract base classes (`LLMProvider` and `EmbeddingProvider`)
decouple the ENTIRE RAG engine from any specific model vendor, expose first-class
**Prompt Caching** hooks (`cached_content` + `cached_tokens` accounting), AND
make unit testing 100% deterministic via `MockLLMProvider` + `LocalEmbeddingProvider`.
===============================================================================
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ImageInput:
    """Decoded binary image passed to multimodal vision LLM providers."""

    data: bytes
    mime_type: str = "image/png"
    filename: str = "image.png"


@dataclass
class LLMResponse:
    """Standardized return object from any LLM backend, including KV-cache token savings."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract interface for Chat / Text Generation models."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider identifier (e.g. 'gemini', 'groq', 'openai', 'mock')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Active model identifier."""

    @abstractmethod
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
        """Generate a complete response asynchronously (supports optional images & KV cache)."""

    @abstractmethod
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
        """Yield generated text tokens incrementally for real-time SSE streaming."""
        if False:  # pragma: no cover - typing helper for AsyncIterator
            yield ""

    async def create_context_cache(
        self,
        *,
        system_prompt: str,
        static_context: str,
        ttl_seconds: int = 3600,
    ) -> str | None:
        """
        Optional hook for providers that support Explicit Server-Side Context Caching
        (e.g., Gemini `caches.create`). Providers that rely on automatic implicit KV
        prefix caching (OpenAI, Groq, Ollama) simply inherit this `None` no-op.
        """
        return None

    async def generate_json(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        fallback: dict[str, Any] | None = None,
        cached_content: str | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """
        Ask the LLM for structured JSON output and parse it defensively.

        RAG Learning Note:
        Agentic RAG relies heavily on structured LLM decisions (Router route,
        CRAG chunk grades, Self-RAG verification, Multi-Query lists). Even with
        `json_mode=True`, models occasionally wrap JSON in ```json ... ``` fences.
        Centralizing defensive extraction here prevents brittle JSONDecodeErrors
        across every agentic component.
        """
        response = await self.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            cached_content=cached_content,
        )
        parsed = extract_json_object(response.content)
        if parsed is None:
            return (fallback if fallback is not None else {}), response
        return parsed, response


class EmbeddingProvider(ABC):
    """Abstract interface for Dense Text Embedding models."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable embedding provider identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality (must match Qdrant collection dimension)."""

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of document passages into L2-normalized dense vectors.
        Note: Asymmetric embedding models (like Gemini) distinguish document
        embeddings (`RETRIEVAL_DOCUMENT`) from query embeddings (`RETRIEVAL_QUERY`).
        """

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query into an L2-normalized dense vector."""


def extract_json_object(text: str) -> dict[str, Any] | None:
    """
    Robustly parse a JSON object from LLM output, handling markdown code fences
    and trailing commentary.
    """
    if not text:
        return None
    cleaned = text.strip()

    # 1. Strip ```json ... ``` fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)

    # 2. Direct parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 3. Fallback: find outermost `{ ... }` block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None
