"""
===============================================================================
ASYNC SQLITE METADATA, PARENT-CHUNK, MEMORY, CACHE & TELEMETRY STORE
===============================================================================
Production Engineering Note:
A vector database alone is NOT enough for production RAG. You also need a
transactional relational store for:
1. Document Registry & Deduplication (`documents` table with `content_hash`)
2. Parent-Child Document Store (`parent_chunks` table — look up full 1400-token
   parent context in O(1) by `parent_id` after vector/BM25 child search!)
3. Child Chunk Inspector (`child_chunks` table — powers UI browsing & auditing)
4. Multi-Turn Conversation Memory (`chat_messages` per `session_id`)
5. Semantic Cache (`semantic_cache` keyed by query embedding + `corpus_version`)
6. Production Observability (`query_traces` logging latency, route, tokens,
   cache hits, and Self-RAG faithfulness scores)

We use SQLite in WAL (Write-Ahead Logging) mode via `aiosqlite` so setup is
zero-dependency while remaining cleanly migratable to PostgreSQL in scale-out.
===============================================================================
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from app.models.schemas import (
    ChildChunk,
    ChunkingStrategy,
    ConversationMessage,
    DocumentRecord,
    ParentChunk,
)


class SQLiteStore:
    """Async relational store for DocChat AI metadata, parents, memory, and cache."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Open SQLite connection with WAL mode and create schema if needed."""
        self._conn = await aiosqlite.connect(str(self._db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")

        await self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS system_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            INSERT OR IGNORE INTO system_state (key, value) VALUES ('corpus_version', '1');

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                parent_chunk_count INTEGER NOT NULL,
                child_chunk_count INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                chunking_strategy TEXT NOT NULL,
                contextual_enrichment INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

            CREATE TABLE IF NOT EXISTS parent_chunks (
                parent_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                document_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                section_title TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_parents_doc ON parent_chunks(doc_id, chunk_index);

            CREATE TABLE IF NOT EXISTS child_chunks (
                chunk_id TEXT PRIMARY KEY,
                parent_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                document_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                section_title TEXT NOT NULL,
                text TEXT NOT NULL,
                enriched_text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                char_start INTEGER NOT NULL DEFAULT 0,
                char_end INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_children_doc ON child_chunks(doc_id, chunk_index);

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages(session_id, id);

            CREATE TABLE IF NOT EXISTS semantic_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                config_fingerprint TEXT NOT NULL,
                corpus_version INTEGER NOT NULL,
                embedding_json TEXT NOT NULL,
                response_json TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cache_version ON semantic_cache(corpus_version, config_fingerprint);

            CREATE TABLE IF NOT EXISTS query_traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                query TEXT NOT NULL,
                route TEXT NOT NULL,
                cache_hit INTEGER NOT NULL,
                total_latency_ms REAL NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                faithfulness_score REAL,
                citation_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStore not initialized. Call `await initialize()` first.")
        return self._conn

    # -------------------------------------------------------------------------
    # Corpus Version (used for instant Semantic Cache invalidation!)
    # -------------------------------------------------------------------------
    async def get_corpus_version(self) -> int:
        async with self.conn.execute(
            "SELECT value FROM system_state WHERE key = 'corpus_version'"
        ) as cur:
            row = await cur.fetchone()
            return int(row["value"]) if row else 1

    async def bump_corpus_version(self) -> int:
        new_ver = (await self.get_corpus_version()) + 1
        await self.conn.execute(
            "UPDATE system_state SET value = ? WHERE key = 'corpus_version'",
            (str(new_ver),),
        )
        await self.conn.commit()
        return new_ver

    # -------------------------------------------------------------------------
    # Documents & Parent/Child Chunks
    # -------------------------------------------------------------------------
    async def find_document_by_hash(self, content_hash: str) -> DocumentRecord | None:
        async with self.conn.execute(
            "SELECT * FROM documents WHERE content_hash = ? LIMIT 1", (content_hash,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_doc(row) if row else None

    async def get_document(self, doc_id: str) -> DocumentRecord | None:
        async with self.conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ) as cur:
            row = await cur.fetchone()
            return self._row_to_doc(row) if row else None

    async def list_documents(self) -> list[DocumentRecord]:
        async with self.conn.execute(
            "SELECT * FROM documents ORDER BY created_at DESC"
        ) as cur:
            rows = await cur.fetchall()
            return [self._row_to_doc(r) for r in rows]

    async def save_document_and_chunks(
        self,
        document: DocumentRecord,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO documents (
                doc_id, filename, file_type, content_hash, file_size_bytes,
                page_count, parent_chunk_count, child_chunk_count, total_tokens,
                chunking_strategy, contextual_enrichment, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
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
                1 if document.contextual_enrichment else 0,
                document.created_at,
            ),
        )

        await self.conn.executemany(
            """
            INSERT INTO parent_chunks (
                parent_id, doc_id, document_name, chunk_index,
                page_number, section_title, text, token_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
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

        await self.conn.executemany(
            """
            INSERT INTO child_chunks (
                chunk_id, parent_id, doc_id, document_name, chunk_index,
                page_number, section_title, text, enriched_text,
                token_count, char_start, char_end, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        await self.conn.commit()
        await self.bump_corpus_version()

    async def delete_document(self, doc_id: str) -> bool:
        cur = await self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        await self.conn.commit()
        if cur.rowcount > 0:
            await self.bump_corpus_version()
            return True
        return False

    async def get_parent_chunks_by_ids(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        """Batch fetch ParentChunks by ID for fast Small-to-Big context expansion."""
        if not parent_ids:
            return {}
        unique_ids = list(dict.fromkeys(parent_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        async with self.conn.execute(
            f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
            unique_ids,
        ) as cur:
            rows = await cur.fetchall()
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
        """Fetch all ordered ParentChunks of a document (used for Summarization & reading sections)."""
        async with self.conn.execute(
            "SELECT * FROM parent_chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
            (doc_id,),
        ) as cur:
            rows = await cur.fetchall()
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
        async with self.conn.execute(
            "SELECT * FROM child_chunks WHERE doc_id = ? ORDER BY chunk_index ASC LIMIT ?",
            (doc_id, limit),
        ) as cur:
            rows = await cur.fetchall()
            return [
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
                    metadata=json.loads(r["metadata_json"] or "{}"),
                )
                for r in rows
            ]

    # -------------------------------------------------------------------------
    # Conversation Memory
    # -------------------------------------------------------------------------
    async def add_chat_message(self, session_id: str, role: str, content: str) -> None:
        await self.conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, datetime.now(UTC).isoformat()),
        )
        await self.conn.commit()

    async def get_chat_history(
        self, session_id: str, limit: int = 10
    ) -> list[ConversationMessage]:
        async with self.conn.execute(
            """
            SELECT role, content, created_at FROM (
                SELECT id, role, content, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
            ) ORDER BY id ASC
            """,
            (session_id, limit),
        ) as cur:
            rows = await cur.fetchall()
            return [
                ConversationMessage(
                    role=r["role"],
                    content=r["content"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    async def clear_chat_history(self, session_id: str) -> None:
        await self.conn.execute(
            "DELETE FROM chat_messages WHERE session_id = ?", (session_id,)
        )
        await self.conn.commit()

    # -------------------------------------------------------------------------
    # Semantic Cache Storage
    # -------------------------------------------------------------------------
    async def get_cache_entries(
        self, corpus_version: int, config_fingerprint: str
    ) -> list[dict[str, Any]]:
        async with self.conn.execute(
            """
            SELECT id, query, embedding_json, response_json, hit_count
            FROM semantic_cache
            WHERE corpus_version = ? AND config_fingerprint = ?
            ORDER BY id DESC
            LIMIT 200
            """,
            (corpus_version, config_fingerprint),
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def put_cache_entry(
        self,
        query: str,
        config_fingerprint: str,
        corpus_version: int,
        embedding: list[float],
        response_json: str,
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO semantic_cache (
                query, config_fingerprint, corpus_version, embedding_json, response_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                query,
                config_fingerprint,
                corpus_version,
                json.dumps(embedding),
                response_json,
                datetime.now(UTC).isoformat(),
            ),
        )
        await self.conn.commit()

    async def increment_cache_hit(self, entry_id: int) -> None:
        await self.conn.execute(
            "UPDATE semantic_cache SET hit_count = hit_count + 1 WHERE id = ?",
            (entry_id,),
        )
        await self.conn.commit()

    async def clear_semantic_cache(self) -> int:
        cur = await self.conn.execute("DELETE FROM semantic_cache")
        await self.conn.commit()
        return cur.rowcount

    async def get_cache_stats(self) -> dict[str, Any]:
        version = await self.get_corpus_version()
        async with self.conn.execute(
            "SELECT COUNT(*) AS entries, COALESCE(SUM(hit_count), 0) AS total_hits "
            "FROM semantic_cache WHERE corpus_version = ?",
            (version,),
        ) as cur:
            row = await cur.fetchone()
            return {
                "corpus_version": version,
                "active_entries": int(row["entries"]) if row else 0,
                "total_hits": int(row["total_hits"]) if row else 0,
            }

    # -------------------------------------------------------------------------
    # Observability Telemetry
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
        faithfulness_score: float | None,
        citation_count: int,
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO query_traces (
                session_id, query, route, cache_hit, total_latency_ms,
                prompt_tokens, completion_tokens, faithfulness_score,
                citation_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                query[:300],
                route,
                1 if cache_hit else 0,
                total_latency_ms,
                prompt_tokens,
                completion_tokens,
                faithfulness_score,
                citation_count,
                datetime.now(UTC).isoformat(),
            ),
        )
        await self.conn.commit()

    async def get_telemetry_summary(self, limit: int = 30) -> dict[str, Any]:
        async with self.conn.execute(
            """
            SELECT
                COUNT(*) AS total_queries,
                COALESCE(AVG(total_latency_ms), 0) AS avg_latency_ms,
                COALESCE(AVG(CASE WHEN cache_hit = 1 THEN 1.0 ELSE 0.0 END), 0) AS cache_hit_rate,
                COALESCE(AVG(faithfulness_score), 0) AS avg_faithfulness,
                COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens
            FROM query_traces
            """
        ) as cur:
            agg = dict(await cur.fetchone())

        async with self.conn.execute(
            "SELECT * FROM query_traces ORDER BY id DESC LIMIT ?", (limit,)
        ) as cur:
            recent = [dict(r) for r in await cur.fetchall()]

        return {
            "total_queries": int(agg["total_queries"]),
            "avg_latency_ms": round(float(agg["avg_latency_ms"]), 1),
            "cache_hit_rate": round(float(agg["cache_hit_rate"]), 3),
            "avg_faithfulness": round(float(agg["avg_faithfulness"]), 3),
            "total_tokens": int(agg["total_tokens"]),
            "recent_traces": recent,
        }

    @staticmethod
    def _row_to_doc(row: aiosqlite.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            content_hash=row["content_hash"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            parent_chunk_count=row["parent_chunk_count"],
            child_chunk_count=row["child_chunk_count"],
            total_tokens=row["total_tokens"],
            chunking_strategy=ChunkingStrategy(row["chunking_strategy"]),
            contextual_enrichment=bool(row["contextual_enrichment"]),
            created_at=row["created_at"],
        )
