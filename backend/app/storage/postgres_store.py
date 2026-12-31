"""
===============================================================================
NEON SERVERLESS POSTGRESQL STORE (`asyncpg` Async Connection Pool)
===============================================================================
Production Engineering Note:
Why Neon Serverless PostgreSQL is a massive upgrade over local SQLite:
1. **Multi-Replica Concurrency**: Multiple FastAPI workers/containers share one
   ACID-compliant cloud PostgreSQL database without file-lock contention.
2. **Serverless Autoscaling & Branching**: Neon separates compute from storage,
   scales smoothly under burst ingestion workloads, and supports instant DB
   branches for staging/testing!
3. **CRITICAL PgBouncer Pooler Gotcha (`statement_cache_size=0`)**:
   Neon's pooled endpoint (`*-pooler.*.aws.neon.tech`) uses PgBouncer in
   **transaction pooling mode**. In transaction pooling, prepared statement
   caches tied to a backend connection cause `InvalidSqlStatementNameError`
   when a pooled connection switches transactions! Setting
   `statement_cache_size=0` and `max_inactive_connection_lifetime=240` makes
   `asyncpg` rock-solid on Neon pooler endpoints!
4. **Full Transactional Integrity**: Saving a document + all ParentChunks + all
   ChildChunks + bumping `corpus_version` happens inside ONE PostgreSQL
   transaction (`async with conn.transaction()`), so partial writes never occur!
===============================================================================
"""

from __future__ import annotations

import json
from typing import Any

import asyncpg

from app.core.logging import get_logger
from app.models.schemas import (
    ChildChunk,
    ChunkingStrategy,
    ConversationMessage,
    DocumentRecord,
    MCPServerRecord,
    MCPToolDefinition,
    ParentChunk,
    UserRecord,
)
from app.storage.relational_base import RelationalStore

logger = get_logger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS docchat_system_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

INSERT INTO docchat_system_state (key, value)
VALUES ('corpus_version', '1')
ON CONFLICT (key) DO NOTHING;

CREATE TABLE IF NOT EXISTS docchat_users (
    user_id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT,
    auth_provider TEXT NOT NULL DEFAULT 'email',
    github_id TEXT UNIQUE,
    avatar_url TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_docchat_users_email ON docchat_users (LOWER(email));

CREATE TABLE IF NOT EXISTS docchat_documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL,
    page_count INTEGER NOT NULL,
    parent_chunk_count INTEGER NOT NULL,
    child_chunk_count INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    chunking_strategy TEXT NOT NULL,
    contextual_enrichment BOOLEAN NOT NULL DEFAULT TRUE,
    owner_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_docchat_docs_hash ON docchat_documents (content_hash);

CREATE TABLE IF NOT EXISTS docchat_parent_chunks (
    parent_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES docchat_documents(doc_id) ON DELETE CASCADE,
    document_name TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    section_title TEXT NOT NULL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docchat_parents_doc
    ON docchat_parent_chunks (doc_id, chunk_index);

CREATE TABLE IF NOT EXISTS docchat_child_chunks (
    chunk_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    doc_id TEXT NOT NULL REFERENCES docchat_documents(doc_id) ON DELETE CASCADE,
    document_name TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    section_title TEXT NOT NULL,
    text TEXT NOT NULL,
    enriched_text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    char_start INTEGER NOT NULL DEFAULT 0,
    char_end INTEGER NOT NULL DEFAULT 0,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_docchat_children_doc
    ON docchat_child_chunks (doc_id, chunk_index);

CREATE TABLE IF NOT EXISTS docchat_chat_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_docchat_chat_session
    ON docchat_chat_messages (session_id, id);

CREATE TABLE IF NOT EXISTS docchat_query_traces (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    query TEXT NOT NULL,
    route TEXT NOT NULL,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    total_latency_ms DOUBLE PRECISION NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    faithfulness_score DOUBLE PRECISION,
    citation_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_docchat_traces_created
    ON docchat_query_traces (id DESC);

CREATE TABLE IF NOT EXISTS docchat_mcp_servers (
    server_id TEXT PRIMARY KEY,
    owner_id TEXT,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    transport TEXT NOT NULL DEFAULT 'streamable_http',
    url TEXT,
    command TEXT,
    args_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    headers_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    env_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    is_builtin BOOLEAN NOT NULL DEFAULT FALSE,
    cached_tools_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'configured',
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_docchat_mcp_owner
    ON docchat_mcp_servers (owner_id, created_at ASC);
"""


class PostgresStore(RelationalStore):
    """Production async PostgreSQL store tuned for Neon Serverless & PgBouncer."""

    def __init__(
        self,
        database_url: str,
        *,
        min_size: int = 2,
        max_size: int = 10,
    ) -> None:
        self._dsn = database_url
        self._min_size = min_size
        self._max_size = max_size
        self._pool: asyncpg.Pool | None = None

    @property
    def backend_name(self) -> str:
        return "neon_postgres"

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("PostgresStore not initialized. Call `await initialize()`.")
        return self._pool

    async def initialize(self) -> None:
        """Create Neon-compatible asyncpg pool and idempotently initialize schema."""
        self._pool = await asyncpg.create_pool(
            dsn=self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            # Essential for Neon PgBouncer transaction pooler compatibility:
            statement_cache_size=0,
            max_inactive_connection_lifetime=240.0,
            command_timeout=30.0,
        )
        async with self._pool.acquire() as conn:
            await conn.execute(_SCHEMA_SQL)
            # Safe idempotent migrations if upgrading older Neon tables
            await conn.execute(
                "ALTER TABLE docchat_query_traces "
                "ADD COLUMN IF NOT EXISTS cached_tokens INTEGER NOT NULL DEFAULT 0;"
            )
            await conn.execute(
                "ALTER TABLE docchat_documents "
                "ADD COLUMN IF NOT EXISTS owner_id TEXT;"
            )
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_docchat_docs_owner "
                "ON docchat_documents (owner_id, created_at DESC);"
            )
        logger.info("neon_postgres_initialized", min_pool=self._min_size, max_pool=self._max_size)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    # -------------------------------------------------------------------------
    # Corpus Version (used for instant Redis Semantic Cache invalidation!)
    # -------------------------------------------------------------------------
    async def get_corpus_version(self) -> int:
        async with self.pool.acquire() as conn:
            val = await conn.fetchval(
                "SELECT value FROM docchat_system_state WHERE key = 'corpus_version'"
            )
            return int(val) if val is not None else 1

    async def bump_corpus_version(self) -> int:
        async with self.pool.acquire() as conn:
            val = await conn.fetchval(
                """
                UPDATE docchat_system_state
                SET value = (value::INTEGER + 1)::TEXT
                WHERE key = 'corpus_version'
                RETURNING value
                """
            )
            return int(val) if val is not None else 1

    # -------------------------------------------------------------------------
    # Documents & Parent/Child Chunks
    # -------------------------------------------------------------------------
    async def find_document_by_hash(
        self, content_hash: str, *, owner_id: str | None = None
    ) -> DocumentRecord | None:
        async with self.pool.acquire() as conn:
            if owner_id is not None:
                row = await conn.fetchrow(
                    "SELECT * FROM docchat_documents WHERE content_hash = $1 AND owner_id = $2 LIMIT 1",
                    content_hash,
                    owner_id,
                )
            else:
                row = await conn.fetchrow(
                    "SELECT * FROM docchat_documents WHERE content_hash = $1 LIMIT 1",
                    content_hash,
                )
            return self._row_to_doc(row) if row else None

    async def get_document(self, doc_id: str) -> DocumentRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM docchat_documents WHERE doc_id = $1", doc_id
            )
            return self._row_to_doc(row) if row else None

    async def list_documents(
        self, *, owner_id: str | None = None
    ) -> list[DocumentRecord]:
        async with self.pool.acquire() as conn:
            if owner_id is not None:
                rows = await conn.fetch(
                    "SELECT * FROM docchat_documents WHERE owner_id = $1 ORDER BY created_at DESC",
                    owner_id,
                )
            else:
                rows = await conn.fetch(
                    "SELECT * FROM docchat_documents ORDER BY created_at DESC"
                )
            return [self._row_to_doc(r) for r in rows]

    async def save_document_and_chunks(
        self,
        document: DocumentRecord,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> None:
        """Atomically persist document, parent chunks, child chunks, and bump corpus_version."""
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO docchat_documents (
                    doc_id, filename, file_type, content_hash, file_size_bytes,
                    page_count, parent_chunk_count, child_chunk_count, total_tokens,
                    chunking_strategy, contextual_enrichment, owner_id
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                """,
                document.doc_id,
                document.filename,
                document.file_type,
                document.content_hash,
                document.file_size_bytes,
                document.page_count,
                document.parent_chunk_count,
                document.child_chunk_count,
                document.total_tokens,
                document.chunking_strategy.value,
                document.contextual_enrichment,
                document.owner_id,
            )

            await conn.executemany(
                """
                INSERT INTO docchat_parent_chunks (
                    parent_id, doc_id, document_name, chunk_index,
                    page_number, section_title, text, token_count
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                """,
                [
                    (
                        p.parent_id,
                        p.doc_id,
                        p.document_name,
                        p.chunk_index,
                        p.page_number,
                        p.section_title,
                        p.text,
                        p.token_count,
                    )
                    for p in parents
                ],
            )

            await conn.executemany(
                """
                INSERT INTO docchat_child_chunks (
                    chunk_id, parent_id, doc_id, document_name, chunk_index,
                    page_number, section_title, text, enriched_text,
                    token_count, char_start, char_end, metadata_json
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb)
                """,
                [
                    (
                        c.chunk_id,
                        c.parent_id,
                        c.doc_id,
                        c.document_name,
                        c.chunk_index,
                        c.page_number,
                        c.section_title,
                        c.text,
                        c.enriched_text,
                        c.token_count,
                        c.char_start,
                        c.char_end,
                        json.dumps(c.metadata),
                    )
                    for c in children
                ],
            )

            await conn.execute(
                """
                UPDATE docchat_system_state
                SET value = (value::INTEGER + 1)::TEXT
                WHERE key = 'corpus_version'
                """
            )

    async def delete_document(self, doc_id: str) -> bool:
        async with self.pool.acquire() as conn, conn.transaction():
            res = await conn.execute(
                "DELETE FROM docchat_documents WHERE doc_id = $1", doc_id
            )
            deleted = res.endswith(" 1") or (not res.endswith(" 0"))
            if deleted:
                await conn.execute(
                    """
                    UPDATE docchat_system_state
                    SET value = (value::INTEGER + 1)::TEXT
                    WHERE key = 'corpus_version'
                    """
                )
            return deleted

    async def get_parent_chunks_by_ids(
        self, parent_ids: list[str]
    ) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM docchat_parent_chunks WHERE parent_id = ANY($1::text[])",
                unique_ids,
            )
            return {
                r["parent_id"]: ParentChunk(
                    parent_id=r["parent_id"],
                    doc_id=r["doc_id"],
                    document_name=r["document_name"],
                    chunk_index=r["chunk_index"],
                    page_number=r["page_number"],
                    section_title=r["section_title"],
                    text=r["text"],
                    token_count=r["token_count"],
                )
                for r in rows
            }

    async def get_document_parent_chunks(self, doc_id: str) -> list[ParentChunk]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM docchat_parent_chunks WHERE doc_id = $1 ORDER BY chunk_index ASC",
                doc_id,
            )
            return [
                ParentChunk(
                    parent_id=r["parent_id"],
                    doc_id=r["doc_id"],
                    document_name=r["document_name"],
                    chunk_index=r["chunk_index"],
                    page_number=r["page_number"],
                    section_title=r["section_title"],
                    text=r["text"],
                    token_count=r["token_count"],
                )
                for r in rows
            ]

    async def get_document_child_chunks(
        self, doc_id: str, limit: int = 100
    ) -> list[ChildChunk]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM docchat_child_chunks
                WHERE doc_id = $1
                ORDER BY chunk_index ASC
                LIMIT $2
                """,
                doc_id,
                limit,
            )
            out: list[ChildChunk] = []
            for r in rows:
                meta = r["metadata_json"]
                if isinstance(meta, str):
                    meta = json.loads(meta or "{}")
                out.append(
                    ChildChunk(
                        chunk_id=r["chunk_id"],
                        parent_id=r["parent_id"],
                        doc_id=r["doc_id"],
                        document_name=r["document_name"],
                        chunk_index=r["chunk_index"],
                        page_number=r["page_number"],
                        section_title=r["section_title"],
                        text=r["text"],
                        enriched_text=r["enriched_text"],
                        token_count=r["token_count"],
                        char_start=r["char_start"],
                        char_end=r["char_end"],
                        metadata=dict(meta or {}),
                    )
                )
            return out

    # -------------------------------------------------------------------------
    # Conversation Memory
    # -------------------------------------------------------------------------
    async def add_chat_message(self, session_id: str, role: str, content: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO docchat_chat_messages (session_id, role, content) VALUES ($1, $2, $3)",
                session_id,
                role,
                content,
            )

    async def get_chat_history(
        self, session_id: str, limit: int = 10
    ) -> list[ConversationMessage]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT role, content, created_at FROM (
                    SELECT id, role, content, created_at
                    FROM docchat_chat_messages
                    WHERE session_id = $1
                    ORDER BY id DESC
                    LIMIT $2
                ) sub
                ORDER BY id ASC
                """,
                session_id,
                limit,
            )
            return [
                ConversationMessage(
                    role=r["role"],
                    content=r["content"],
                    created_at=r["created_at"].isoformat(),
                )
                for r in rows
            ]

    async def clear_chat_history(self, session_id: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "DELETE FROM docchat_chat_messages WHERE session_id = $1",
                session_id,
            )

    # -------------------------------------------------------------------------
    # Production Observability & Prompt-Cache Telemetry
    # -------------------------------------------------------------------------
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
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO docchat_query_traces (
                    session_id, query, route, cache_hit, total_latency_ms,
                    prompt_tokens, completion_tokens, cached_tokens,
                    faithfulness_score, citation_count
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                """,
                session_id,
                query[:300],
                route,
                cache_hit,
                total_latency_ms,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                faithfulness_score,
                citation_count,
            )

    async def get_telemetry_summary(self, limit: int = 30) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            agg = await conn.fetchrow(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    COALESCE(AVG(total_latency_ms), 0) AS avg_latency_ms,
                    COALESCE(AVG(CASE WHEN cache_hit THEN 1.0 ELSE 0.0 END), 0) AS cache_hit_rate,
                    COALESCE(AVG(faithfulness_score), 0) AS avg_faithfulness,
                    COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS total_cached_tokens
                FROM docchat_query_traces
                """
            )
            recent_rows = await conn.fetch(
                "SELECT * FROM docchat_query_traces ORDER BY id DESC LIMIT $1", limit
            )

        recent = [
            {
                "id": int(r["id"]),
                "session_id": r["session_id"],
                "query": r["query"],
                "route": r["route"],
                "cache_hit": 1 if r["cache_hit"] else 0,
                "total_latency_ms": float(r["total_latency_ms"]),
                "prompt_tokens": int(r["prompt_tokens"]),
                "completion_tokens": int(r["completion_tokens"]),
                "cached_tokens": int(r["cached_tokens"]),
                "faithfulness_score": (
                    float(r["faithfulness_score"])
                    if r["faithfulness_score"] is not None
                    else None
                ),
                "citation_count": int(r["citation_count"]),
                "created_at": r["created_at"].isoformat(),
            }
            for r in recent_rows
        ]
        return {
            "total_queries": int(agg["total_queries"]),
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 1),
            "cache_hit_rate": round(float(agg["cache_hit_rate"]), 3),
            "avg_faithfulness": round(float(agg["avg_faithfulness"]), 3),
            "total_tokens": int(agg["total_tokens"]),
            "total_cached_tokens": int(agg["total_cached_tokens"]),
            "recent_traces": recent,
        }

    @staticmethod
    def _row_to_doc(row: asyncpg.Record) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            content_hash=row["content_hash"],
            file_size_bytes=int(row["file_size_bytes"]),
            page_count=int(row["page_count"]),
            parent_chunk_count=int(row["parent_chunk_count"]),
            child_chunk_count=int(row["child_chunk_count"]),
            total_tokens=int(row["total_tokens"]),
            chunking_strategy=ChunkingStrategy(row["chunking_strategy"]),
            contextual_enrichment=bool(row["contextual_enrichment"]),
            owner_id=row.get("owner_id"),
            created_at=row["created_at"].isoformat(),
        )

    # -------------------------------------------------------------------------
    # User Authentication Persistence (Neon PostgreSQL)
    # -------------------------------------------------------------------------
    @staticmethod
    def _row_to_user(row: asyncpg.Record) -> UserRecord:
        provider = row["auth_provider"] if row["auth_provider"] in ("email", "github") else "email"
        return UserRecord(
            user_id=row["user_id"],
            email=row["email"],
            full_name=row["full_name"],
            password_hash=row["password_hash"],
            auth_provider=provider,
            github_id=row["github_id"],
            avatar_url=row["avatar_url"],
            created_at=row["created_at"].isoformat(),
        )

    async def create_user(self, user: UserRecord) -> UserRecord:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO docchat_users (
                    user_id, email, full_name, password_hash,
                    auth_provider, github_id, avatar_url
                ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                RETURNING *
                """,
                user.user_id,
                user.email.strip().lower(),
                user.full_name.strip(),
                user.password_hash,
                user.auth_provider,
                user.github_id,
                user.avatar_url,
            )
            return self._row_to_user(row)

    async def get_user_by_email(self, email: str) -> UserRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM docchat_users WHERE LOWER(email) = LOWER($1) LIMIT 1",
                email.strip(),
            )
            return self._row_to_user(row) if row else None

    async def get_user_by_id(self, user_id: str) -> UserRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM docchat_users WHERE user_id = $1 LIMIT 1",
                user_id,
            )
            return self._row_to_user(row) if row else None

    async def get_user_by_github_id(self, github_id: str) -> UserRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM docchat_users WHERE github_id = $1 LIMIT 1",
                github_id,
            )
            return self._row_to_user(row) if row else None

    async def update_user_profile(
        self,
        user_id: str,
        *,
        full_name: str | None = None,
        password_hash: str | None = None,
        avatar_url: str | None = None,
    ) -> UserRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE docchat_users
                SET full_name = COALESCE($2, full_name),
                    password_hash = COALESCE($3, password_hash),
                    avatar_url = COALESCE($4, avatar_url),
                    updated_at = NOW()
                WHERE user_id = $1
                RETURNING *
                """,
                user_id,
                full_name.strip() if full_name is not None else None,
                password_hash,
                avatar_url,
            )
            return self._row_to_user(row) if row else None

    # -------------------------------------------------------------------------
    # Universal MCP Server Registry Persistence (Neon PostgreSQL)
    # -------------------------------------------------------------------------
    @staticmethod
    def _parse_json_field(val: Any, default: Any) -> Any:
        if val is None:
            return default
        if isinstance(val, str):
            try:
                return json.loads(val)
            except Exception:
                return default
        return val

    @classmethod
    def _row_to_mcp_server(cls, row: asyncpg.Record) -> MCPServerRecord:
        raw_tools = cls._parse_json_field(row["cached_tools_json"], [])
        tools = [MCPToolDefinition.model_validate(t) for t in raw_tools if isinstance(t, dict)]
        transport = row["transport"]
        if transport not in ("builtin", "streamable_http", "sse", "stdio"):
            transport = "streamable_http"
        status = row["status"]
        if status not in ("connected", "configured", "error", "disabled"):
            status = "configured"
        return MCPServerRecord(
            server_id=row["server_id"],
            owner_id=row["owner_id"],
            name=row["name"],
            description=row["description"] or "",
            transport=transport,
            url=row["url"],
            command=row["command"],
            args=list(cls._parse_json_field(row["args_json"], [])),
            headers=dict(cls._parse_json_field(row["headers_json"], {})),
            env=dict(cls._parse_json_field(row["env_json"], {})),
            enabled=bool(row["enabled"]),
            is_builtin=bool(row["is_builtin"]),
            cached_tools=tools,
            status=status,
            last_error=row["last_error"],
            created_at=row["created_at"].isoformat(),
            updated_at=row["updated_at"].isoformat(),
        )

    async def create_mcp_server(self, server: MCPServerRecord) -> MCPServerRecord:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO docchat_mcp_servers (
                    server_id, owner_id, name, description, transport,
                    url, command, args_json, headers_json, env_json,
                    enabled, is_builtin, cached_tools_json, status, last_error
                ) VALUES (
                    $1, $2, $3, $4, $5,
                    $6, $7, $8::jsonb, $9::jsonb, $10::jsonb,
                    $11, $12, $13::jsonb, $14, $15
                )
                RETURNING *
                """,
                server.server_id,
                server.owner_id,
                server.name,
                server.description,
                server.transport,
                server.url,
                server.command,
                json.dumps(server.args),
                json.dumps(server.headers),
                json.dumps(server.env),
                server.enabled,
                server.is_builtin,
                json.dumps([t.model_dump() for t in server.cached_tools]),
                server.status,
                server.last_error,
            )
            return self._row_to_mcp_server(row)

    async def list_mcp_servers(
        self, *, owner_id: str | None = None
    ) -> list[MCPServerRecord]:
        async with self.pool.acquire() as conn:
            if owner_id is not None:
                rows = await conn.fetch(
                    """
                    SELECT * FROM docchat_mcp_servers
                    WHERE owner_id = $1
                    ORDER BY created_at ASC
                    """,
                    owner_id,
                )
            else:
                rows = await conn.fetch(
                    "SELECT * FROM docchat_mcp_servers ORDER BY created_at ASC"
                )
            return [self._row_to_mcp_server(r) for r in rows]

    async def get_mcp_server(self, server_id: str) -> MCPServerRecord | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM docchat_mcp_servers WHERE server_id = $1 LIMIT 1",
                server_id,
            )
            return self._row_to_mcp_server(row) if row else None

    async def update_mcp_server(self, server: MCPServerRecord) -> MCPServerRecord:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE docchat_mcp_servers
                SET name = $2,
                    description = $3,
                    url = $4,
                    command = $5,
                    args_json = $6::jsonb,
                    headers_json = $7::jsonb,
                    env_json = $8::jsonb,
                    enabled = $9,
                    cached_tools_json = $10::jsonb,
                    status = $11,
                    last_error = $12,
                    updated_at = NOW()
                WHERE server_id = $1
                RETURNING *
                """,
                server.server_id,
                server.name,
                server.description,
                server.url,
                server.command,
                json.dumps(server.args),
                json.dumps(server.headers),
                json.dumps(server.env),
                server.enabled,
                json.dumps([t.model_dump() for t in server.cached_tools]),
                server.status,
                server.last_error,
            )
            return self._row_to_mcp_server(row) if row else server

    async def delete_mcp_server(self, server_id: str) -> bool:
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM docchat_mcp_servers WHERE server_id = $1",
                server_id,
            )
            return result.endswith(" 1")
