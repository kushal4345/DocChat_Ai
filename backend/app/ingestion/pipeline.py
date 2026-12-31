"""
===============================================================================
END-TO-END DOCUMENT INGESTION PIPELINE
===============================================================================
RAG Learning Note:
Follow the 7 production stages every uploaded file passes through here:

  [1] Security Validation     -> Extension allowlist, size limit, safe filename
  [2] SHA-256 Deduplication   -> Skip expensive re-embedding if exact file exists
  [3] Multi-Format Parsing    -> Extract page- & heading-tracked `ParsedPage`s
  [4] Indirect Injection Scan -> Neutralize hidden prompt-injection text in docs
  [5] Advanced Chunking       -> Parent-Child / Recursive / Semantic / Fixed
                                 + Anthropic Contextual Enrichment prefix
  [6] Batch Dense Embedding   -> Vectorize `enriched_text` via EmbeddingProvider
  [7] Tri-Store Persistence   -> Write to Qdrant (dense) + BM25 (sparse) +
                                 Neon PostgreSQL (parents/metadata) & invalidate cache!
===============================================================================
"""

from __future__ import annotations

import uuid
from pathlib import Path

from app.core.config import Settings
from app.core.logging import get_logger, measure_ms
from app.guardrails.security import IMAGE_EXTENSIONS, scan_prompt_injection, validate_upload
from app.ingestion.chunkers import chunk_document
from app.ingestion.parsers import compute_content_hash, parse_document
from app.models.schemas import ChunkingStrategy, DocumentRecord, IngestionResult, ParsedPage
from app.providers.base import EmbeddingProvider, ImageInput, LLMProvider
from app.storage.bm25_store import BM25Store
from app.storage.relational_base import RelationalStore
from app.storage.vector_store import QdrantVectorStore

logger = get_logger(__name__)

_EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_IMAGE_OCR_PROMPT = (
    "You are a precision Document Vision & OCR engine.\n"
    "Transcribe all visible text from this image accurately, preserve headings and bullet lists, "
    "convert any visible tables into clean Markdown tables, extract chart axes/labels/numbers, "
    "and add a brief 2-sentence visual summary of diagrams or scenes shown. "
    "Output clean structured Markdown only."
)


class IngestionPipeline:
    """Orchestrates parsing (text + multimodal Vision OCR), chunking, embedding, and tri-store indexing."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        db_store: RelationalStore,
        vector_store: QdrantVectorStore,
        bm25_store: BM25Store,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_provider
        self._db = db_store
        self._vectors = vector_store
        self._bm25 = bm25_store
        self._llm = llm_provider

    async def _parse_image_via_vision(
        self, filename: str, ext: str, file_bytes: bytes
    ) -> list[ParsedPage]:
        """Extract searchable text, tables, and visual summary from an image using Vision LLM."""
        if self._llm is None:
            raise ValueError(
                "Image document indexing requires a multimodal LLM provider configured."
            )
        mime = _EXT_TO_MIME.get(ext, "image/png")
        resp = await self._llm.generate(
            _IMAGE_OCR_PROMPT,
            system_prompt="You are a meticulous multimodal Document Vision OCR assistant.",
            temperature=0.0,
            max_tokens=2048,
            images=[ImageInput(data=file_bytes, mime_type=mime, filename=filename)],
        )
        extracted = resp.content.strip()
        if not extracted:
            raise ValueError(f"Could not extract readable content from image '{filename}'.")
        return [
            ParsedPage(
                page_number=1,
                text=extracted,
                section_title=f"Image: {filename}",
            )
        ]

    async def ingest_bytes(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        chunking_strategy: ChunkingStrategy | None = None,
        contextual_enrichment: bool | None = None,
        force_reindex: bool = False,
        owner_id: str | None = None,
    ) -> IngestionResult:
        """Ingest raw file bytes through the full RAG indexing pipeline."""
        with measure_ms() as timer:
            # Stage 1: Validate upload security constraints
            safe_name, ext = validate_upload(
                filename,
                file_bytes,
                max_size_mb=self._settings.max_upload_size_mb,
            )

            # Stage 2: SHA-256 Deduplication (per-user idempotent ingestion)
            content_hash = compute_content_hash(file_bytes)
            existing = await self._db.find_document_by_hash(
                content_hash, owner_id=owner_id
            )
            if existing is not None and not force_reindex:
                logger.info(
                    "ingestion_deduplicated",
                    filename=safe_name,
                    doc_id=existing.doc_id,
                )
                return IngestionResult(
                    document=existing,
                    deduplicated=True,
                    warnings=["Identical document already indexed; reused existing index."],
                    duration_ms=timer.duration_ms,
                )

            if existing is not None and force_reindex:
                await self.delete_document(existing.doc_id)

            # Stage 3: Format-specific parsing (text docs OR multimodal Vision OCR for images)
            if ext in IMAGE_EXTENSIONS:
                pages = await self._parse_image_via_vision(safe_name, ext, file_bytes)
            else:
                pages = parse_document(safe_name, file_bytes)

            # Stage 4: Indirect prompt-injection scan on untrusted document content
            warnings: list[str] = []
            if self._settings.enable_prompt_injection_guard:
                for page in pages:
                    check = scan_prompt_injection(page.text, neutralize=True)
                    if not check.is_safe:
                        page.text = check.sanitized_text
                        warnings.append(
                            f"Page {page.page_number}: neutralized suspicious "
                            f"prompt-injection text ({', '.join(check.matched_rules)})."
                        )

            # Stage 5: Chunking + Contextual Retrieval Enrichment
            strategy = chunking_strategy or ChunkingStrategy(
                self._settings.default_chunking_strategy
            )
            use_context = (
                self._settings.enable_contextual_enrichment
                if contextual_enrichment is None
                else contextual_enrichment
            )
            doc_id = f"doc_{uuid.uuid4().hex[:12]}"

            parents, children = await chunk_document(
                doc_id=doc_id,
                document_name=safe_name,
                pages=pages,
                strategy=strategy,
                child_chunk_size=self._settings.child_chunk_size,
                child_chunk_overlap=self._settings.child_chunk_overlap,
                parent_chunk_size=self._settings.parent_chunk_size,
                parent_chunk_overlap=self._settings.parent_chunk_overlap,
                contextual_enrichment=use_context,
                embedding_provider=self._embeddings,
            )

            if not children:
                raise ValueError(f"Chunking produced zero chunks for '{safe_name}'.")

            # Stage 6: Batch embed `enriched_text` (Contextual Retrieval vectors!)
            enriched_texts = [c.enriched_text for c in children]
            vectors = await self._embeddings.embed_texts(enriched_texts)

            # Stage 7: Persist across all 3 stores (Qdrant + BM25 + Neon Postgres)
            total_tokens = sum(p.token_count for p in parents)
            doc_record = DocumentRecord(
                doc_id=doc_id,
                filename=safe_name,
                file_type=ext.lstrip("."),
                content_hash=content_hash,
                file_size_bytes=len(file_bytes),
                page_count=len(pages),
                parent_chunk_count=len(parents),
                child_chunk_count=len(children),
                total_tokens=total_tokens,
                chunking_strategy=strategy,
                contextual_enrichment=use_context,
                owner_id=owner_id,
            )

            await self._vectors.upsert_chunks(children, vectors)
            await self._bm25.add_chunks(children)
            await self._db.save_document_and_chunks(doc_record, parents, children)

        logger.info(
            "ingestion_completed",
            doc_id=doc_id,
            filename=safe_name,
            strategy=strategy.value,
            pages=len(pages),
            parents=len(parents),
            children=len(children),
            duration_ms=timer.duration_ms,
        )

        return IngestionResult(
            document=doc_record,
            deduplicated=False,
            warnings=warnings,
            duration_ms=timer.duration_ms,
        )

    async def ingest_file_path(
        self,
        file_path: Path,
        chunking_strategy: ChunkingStrategy | None = None,
        owner_id: str | None = None,
    ) -> IngestionResult:
        """Convenience helper to ingest a local file (e.g., sample documents)."""
        return await self.ingest_bytes(
            filename=file_path.name,
            file_bytes=file_path.read_bytes(),
            chunking_strategy=chunking_strategy,
            owner_id=owner_id,
        )

    async def ingest_parsed_pages(
        self,
        *,
        filename: str,
        file_type: str,
        pages: list[ParsedPage],
        content_hash: str,
        file_size_bytes: int,
        chunking_strategy: ChunkingStrategy | None = None,
        contextual_enrichment: bool | None = None,
        force_reindex: bool = False,
        owner_id: str | None = None,
    ) -> IngestionResult:
        """
        Ingest pre-parsed pages (such as a GitHub repository's source files or
        structured external MCP content) cleanly through the tri-store RAG pipeline.
        """
        with measure_ms() as timer:
            if not pages:
                raise ValueError(f"No readable pages provided for '{filename}'.")

            existing = await self._db.find_document_by_hash(
                content_hash, owner_id=owner_id
            )
            if existing is not None and not force_reindex:
                return IngestionResult(
                    document=existing,
                    deduplicated=True,
                    warnings=["Identical source already indexed; reused existing index."],
                    duration_ms=timer.duration_ms,
                )
            if existing is not None and force_reindex:
                await self.delete_document(existing.doc_id)

            warnings: list[str] = []
            if self._settings.enable_prompt_injection_guard:
                for page in pages:
                    check = scan_prompt_injection(page.text, neutralize=True)
                    if not check.is_safe:
                        page.text = check.sanitized_text
                        warnings.append(
                            f"Section {page.page_number}: neutralized suspicious prompt-injection text."
                        )

            strategy = chunking_strategy or ChunkingStrategy(
                self._settings.default_chunking_strategy
            )
            use_context = (
                self._settings.enable_contextual_enrichment
                if contextual_enrichment is None
                else contextual_enrichment
            )
            doc_id = f"doc_{uuid.uuid4().hex[:12]}"

            parents, children = await chunk_document(
                doc_id=doc_id,
                document_name=filename,
                pages=pages,
                strategy=strategy,
                child_chunk_size=self._settings.child_chunk_size,
                child_chunk_overlap=self._settings.child_chunk_overlap,
                parent_chunk_size=self._settings.parent_chunk_size,
                parent_chunk_overlap=self._settings.parent_chunk_overlap,
                contextual_enrichment=use_context,
                embedding_provider=self._embeddings,
            )
            if not children:
                raise ValueError(f"Chunking produced zero chunks for '{filename}'.")

            enriched_texts = [c.enriched_text for c in children]
            vectors = await self._embeddings.embed_texts(enriched_texts)
            total_tokens = sum(p.token_count for p in parents)

            doc_record = DocumentRecord(
                doc_id=doc_id,
                filename=filename,
                file_type=file_type.lstrip(".") or "repo",
                content_hash=content_hash,
                file_size_bytes=file_size_bytes,
                page_count=len(pages),
                parent_chunk_count=len(parents),
                child_chunk_count=len(children),
                total_tokens=total_tokens,
                chunking_strategy=strategy,
                contextual_enrichment=use_context,
                owner_id=owner_id,
            )

            await self._vectors.upsert_chunks(children, vectors)
            await self._bm25.add_chunks(children)
            await self._db.save_document_and_chunks(doc_record, parents, children)

        return IngestionResult(
            document=doc_record,
            deduplicated=False,
            warnings=warnings,
            duration_ms=timer.duration_ms,
        )

    async def delete_document(self, doc_id: str) -> bool:
        """Remove a document cleanly from Qdrant, BM25, and Neon Postgres (bumping cache version)."""
        await self._vectors.delete_by_doc_id(doc_id)
        await self._bm25.delete_by_doc_id(doc_id)
        deleted = await self._db.delete_document(doc_id)
        if deleted:
            logger.info("document_deleted", doc_id=doc_id)
        return deleted
