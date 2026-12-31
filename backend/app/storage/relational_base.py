"""
===============================================================================
ABSTRACT RELATIONAL STORE INTERFACE & IN-MEMORY TEST STORE (Zero SQLite!)
===============================================================================
Production Engineering Note:
By defining a clean `RelationalStore` contract:
- **Production / Development** runs against **Neon Serverless PostgreSQL**
  (`PostgresStore` powered by `asyncpg` connection pooling).
- **Offline CI / Unit Tests** (where `DATABASE_URL` is intentionally unset)
  use `InMemoryRelationalStore` (pure-Python dicts/lists — zero SQLite files,
  zero external DB latency, 100% deterministic!).
===============================================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from app.models.schemas import (
    ChildChunk,
    ConversationMessage,
    DocumentRecord,
    MCPServerRecord,
    ParentChunk,
    UserRecord,
)


class RelationalStore(ABC):
    """Contract for relational metadata, parent chunks, memory, and telemetry."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier exposed in `/api/system/info` (e.g. 'neon_postgres')."""

    @abstractmethod
    async def initialize(self) -> None:
        """Connect and ensure database schema exists."""

    @abstractmethod
    async def close(self) -> None:
        """Gracefully close connections / pools."""

    @abstractmethod
    async def get_corpus_version(self) -> int: ...

    @abstractmethod
    async def bump_corpus_version(self) -> int: ...

    @abstractmethod
    async def find_document_by_hash(
        self, content_hash: str, *, owner_id: str | None = None
    ) -> DocumentRecord | None: ...

    @abstractmethod
    async def get_document(self, doc_id: str) -> DocumentRecord | None: ...

    @abstractmethod
    async def list_documents(
        self, *, owner_id: str | None = None
    ) -> list[DocumentRecord]: ...

    @abstractmethod
    async def save_document_and_chunks(
        self,
        document: DocumentRecord,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> None: ...

    @abstractmethod
    async def delete_document(self, doc_id: str) -> bool: ...

    @abstractmethod
    async def get_parent_chunks_by_ids(
        self, parent_ids: list[str]
    ) -> dict[str, ParentChunk]: ...

    @abstractmethod
    async def get_document_parent_chunks(self, doc_id: str) -> list[ParentChunk]: ...

    @abstractmethod
    async def get_document_child_chunks(
        self, doc_id: str, limit: int = 100
    ) -> list[ChildChunk]: ...

    @abstractmethod
    async def add_chat_message(self, session_id: str, role: str, content: str) -> None: ...

    @abstractmethod
    async def get_chat_history(
        self, session_id: str, limit: int = 10
    ) -> list[ConversationMessage]: ...

    @abstractmethod
    async def clear_chat_history(self, session_id: str) -> None: ...

    @abstractmethod
    async def log_query_trace(
        self,
        *,
        session_id: str,
        query: str,
        route: str,
        cache_hit: bool,
        total_latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        faithfulness_score: float | None,
        citation_count: int,
    ) -> None: ...

    @abstractmethod
    async def get_telemetry_summary(self, limit: int = 30) -> dict[str, Any]: ...

    # User Authentication Persistence
    @abstractmethod
    async def create_user(self, user: UserRecord) -> UserRecord: ...

    @abstractmethod
    async def get_user_by_email(self, email: str) -> UserRecord | None: ...

    @abstractmethod
    async def get_user_by_id(self, user_id: str) -> UserRecord | None: ...

    @abstractmethod
    async def get_user_by_github_id(self, github_id: str) -> UserRecord | None: ...

    @abstractmethod
    async def update_user_profile(
        self,
        user_id: str,
        *,
        full_name: str | None = None,
        password_hash: str | None = None,
        avatar_url: str | None = None,
    ) -> UserRecord | None: ...

    # Universal Pluggable MCP Server Registry Persistence
    @abstractmethod
    async def create_mcp_server(self, server: MCPServerRecord) -> MCPServerRecord: ...

    @abstractmethod
    async def list_mcp_servers(
        self, *, owner_id: str | None = None
    ) -> list[MCPServerRecord]: ...

    @abstractmethod
    async def get_mcp_server(self, server_id: str) -> MCPServerRecord | None: ...

    @abstractmethod
    async def update_mcp_server(self, server: MCPServerRecord) -> MCPServerRecord: ...

    @abstractmethod
    async def delete_mcp_server(self, server_id: str) -> bool: ...


class InMemoryRelationalStore(RelationalStore):
    """
    Zero-dependency pure-Python relational store used ONLY when `DATABASE_URL`
    is not provided (e.g., offline GitHub Actions CI unit tests).
    """

    def __init__(self) -> None:
        self._corpus_version = 1
        self._documents: dict[str, DocumentRecord] = {}
        self._parents: dict[str, ParentChunk] = {}
        self._children: dict[str, ChildChunk] = {}
        self._messages: dict[str, list[ConversationMessage]] = {}
        self._traces: list[dict[str, Any]] = []
        self._users: dict[str, UserRecord] = {}
        self._mcp_servers: dict[str, MCPServerRecord] = {}

    @property
    def backend_name(self) -> str:
        return "in_memory_test"

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def get_corpus_version(self) -> int:
        return self._corpus_version

    async def bump_corpus_version(self) -> int:
        self._corpus_version += 1
        return self._corpus_version

    async def find_document_by_hash(
        self, content_hash: str, *, owner_id: str | None = None
    ) -> DocumentRecord | None:
        for doc in self._documents.values():
            if doc.content_hash != content_hash:
                continue
            if owner_id is not None and doc.owner_id != owner_id:
                continue
            return doc
        return None

    async def get_document(self, doc_id: str) -> DocumentRecord | None:
        return self._documents.get(doc_id)

    async def list_documents(
        self, *, owner_id: str | None = None
    ) -> list[DocumentRecord]:
        docs = self._documents.values()
        if owner_id is not None:
            docs = [d for d in docs if d.owner_id == owner_id]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

    async def save_document_and_chunks(
        self,
        document: DocumentRecord,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> None:
        self._documents[document.doc_id] = document
        for p in parents:
            self._parents[p.parent_id] = p
        for c in children:
            self._children[c.chunk_id] = c
        await self.bump_corpus_version()

    async def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._documents:
            return False
        del self._documents[doc_id]
        self._parents = {
            pid: p for pid, p in self._parents.items() if p.doc_id != doc_id
        }
        self._children = {
            cid: c for cid, c in self._children.items() if c.doc_id != doc_id
        }
        await self.bump_corpus_version()
        return True

    async def get_parent_chunks_by_ids(
        self, parent_ids: list[str]
    ) -> dict[str, ParentChunk]:
        return {pid: self._parents[pid] for pid in parent_ids if pid in self._parents}

    async def get_document_parent_chunks(self, doc_id: str) -> list[ParentChunk]:
        return sorted(
            (p for p in self._parents.values() if p.doc_id == doc_id),
            key=lambda p: p.chunk_index,
        )

    async def get_document_child_chunks(
        self, doc_id: str, limit: int = 100
    ) -> list[ChildChunk]:
        ordered = sorted(
            (c for c in self._children.values() if c.doc_id == doc_id),
            key=lambda c: c.chunk_index,
        )
        return ordered[:limit]

    async def add_chat_message(self, session_id: str, role: str, content: str) -> None:
        self._messages.setdefault(session_id, []).append(
            ConversationMessage(
                role=role, content=content, created_at=datetime.now(UTC).isoformat()
            )
        )

    async def get_chat_history(
        self, session_id: str, limit: int = 10
    ) -> list[ConversationMessage]:
        return list(self._messages.get(session_id, [])[-limit:])

    async def clear_chat_history(self, session_id: str) -> None:
        self._messages.pop(session_id, None)

    async def log_query_trace(
        self,
        *,
        session_id: str,
        query: str,
        route: str,
        cache_hit: bool,
        total_latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int,
        faithfulness_score: float | None,
        citation_count: int,
    ) -> None:
        self._traces.append(
            {
                "id": len(self._traces) + 1,
                "session_id": session_id,
                "query": query[:300],
                "route": route,
                "cache_hit": 1 if cache_hit else 0,
                "total_latency_ms": total_latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "faithfulness_score": faithfulness_score,
                "citation_count": citation_count,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )

    async def get_telemetry_summary(self, limit: int = 30) -> dict[str, Any]:
        total = len(self._traces)
        if total == 0:
            return {
                "total_queries": 0,
                "avg_latency_ms": 0.0,
                "cache_hit_rate": 0.0,
                "avg_faithfulness": 0.0,
                "total_tokens": 0,
                "total_cached_tokens": 0,
                "recent_traces": [],
            }
        avg_lat = sum(t["total_latency_ms"] for t in self._traces) / total
        cache_rate = sum(t["cache_hit"] for t in self._traces) / total
        faith_vals = [
            t["faithfulness_score"]
            for t in self._traces
            if t["faithfulness_score"] is not None
        ]
        avg_faith = sum(faith_vals) / len(faith_vals) if faith_vals else 0.0
        total_tokens = sum(
            t["prompt_tokens"] + t["completion_tokens"] for t in self._traces
        )
        total_cached = sum(t["cached_tokens"] for t in self._traces)
        return {
            "total_queries": total,
            "avg_latency_ms": round(avg_lat, 1),
            "cache_hit_rate": round(cache_rate, 3),
            "avg_faithfulness": round(avg_faith, 3),
            "total_tokens": total_tokens,
            "total_cached_tokens": total_cached,
            "recent_traces": list(reversed(self._traces[-limit:])),
        }

    # -------------------------------------------------------------------------
    # User Authentication Persistence (In-Memory Test Store)
    # -------------------------------------------------------------------------
    async def create_user(self, user: UserRecord) -> UserRecord:
        self._users[user.user_id] = user
        return user

    async def get_user_by_email(self, email: str) -> UserRecord | None:
        target = email.strip().lower()
        for u in self._users.values():
            if u.email.lower() == target:
                return u
        return None

    async def get_user_by_id(self, user_id: str) -> UserRecord | None:
        return self._users.get(user_id)

    async def get_user_by_github_id(self, github_id: str) -> UserRecord | None:
        for u in self._users.values():
            if u.github_id == github_id:
                return u
        return None

    async def update_user_profile(
        self,
        user_id: str,
        *,
        full_name: str | None = None,
        password_hash: str | None = None,
        avatar_url: str | None = None,
    ) -> UserRecord | None:
        user = self._users.get(user_id)
        if user is None:
            return None
        updates: dict[str, Any] = {}
        if full_name is not None:
            updates["full_name"] = full_name
        if password_hash is not None:
            updates["password_hash"] = password_hash
        if avatar_url is not None:
            updates["avatar_url"] = avatar_url
        updated = user.model_copy(update=updates)
        self._users[user_id] = updated
        return updated

    # -------------------------------------------------------------------------
    # Universal MCP Server Registry (In-Memory Test Store)
    # -------------------------------------------------------------------------
    async def create_mcp_server(self, server: MCPServerRecord) -> MCPServerRecord:
        self._mcp_servers[server.server_id] = server
        return server

    async def list_mcp_servers(
        self, *, owner_id: str | None = None
    ) -> list[MCPServerRecord]:
        servers = list(self._mcp_servers.values())
        if owner_id is not None:
            servers = [s for s in servers if s.owner_id == owner_id]
        return sorted(servers, key=lambda s: s.created_at)

    async def get_mcp_server(self, server_id: str) -> MCPServerRecord | None:
        return self._mcp_servers.get(server_id)

    async def update_mcp_server(self, server: MCPServerRecord) -> MCPServerRecord:
        updated = server.model_copy(update={"updated_at": datetime.now(UTC).isoformat()})
        self._mcp_servers[server.server_id] = updated
        return updated

    async def delete_mcp_server(self, server_id: str) -> bool:
        return self._mcp_servers.pop(server_id, None) is not None
