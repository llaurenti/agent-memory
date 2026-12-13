"""Hexagonal port definitions (Protocol interfaces) for agent-memory."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Protocol

from agent_memory.domain import (
    AccessScope,
    DocumentMeta,
    DocumentRecord,
    IndexEntry,
    MemoryUri,
    ScrubResult,
)


class DocumentStorePort(Protocol):
    """Canonical Git-backed Markdown + YAML frontmatter store (rejects symlinks via lstat/O_NOFOLLOW)."""

    def write_lock(self) -> AbstractContextManager[None]: ...

    def write_document(
        self,
        doc: DocumentRecord,
        *,
        create_only: bool = False,
    ) -> tuple[DocumentMeta, bytes]:
        """Atomically persist doc; returns (meta, raw_bytes)."""
        ...

    def read_document(self, uri: MemoryUri) -> tuple[DocumentRecord, bytes] | None: ...

    def read_raw_bytes(self, uri: MemoryUri) -> bytes | None:
        """Containment- and symlink-checked raw bytes for freshness check without YAML re-parse."""
        ...

    def delete_document(self, uri: MemoryUri) -> bool: ...

    def iter_documents(self) -> Iterator[tuple[DocumentRecord, bytes] | tuple[str, str]]:
        """Yields (DocumentRecord, raw_bytes) or ('warning', message) for skipped files/symlinks."""
        ...


class SearchIndexPort(Protocol):
    """Disposable derived index (SQLite FTS5 BM25 + optional stored float32 vectors).

    Implementations MUST NEVER use SQL LIKE/GLOB for ACLs and MUST enforce scope.can_read(uri).
    """

    def upsert(
        self,
        doc: DocumentRecord,
        *,
        embedding: tuple[float, ...] | None = None,
        embedding_model: str = "",
    ) -> None: ...

    def delete(self, uri: str) -> None: ...

    def replace_all(self, entries: Sequence[IndexEntry]) -> None:
        """Atomically replace all index + embedding rows in a single transaction."""
        ...

    def search_bm25(
        self,
        *,
        query: str,
        scope: AccessScope,
        limit: int,
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
    ) -> list[tuple[DocumentMeta, str, float]]: ...

    def search_vectors(
        self,
        *,
        query_vector: tuple[float, ...],
        model: str,
        scope: AccessScope,
        limit: int,
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
    ) -> list[tuple[DocumentMeta, float]]: ...

    def list_documents(
        self,
        *,
        scope: AccessScope,
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
        limit: int = 50,
    ) -> list[DocumentMeta]: ...

    def coverage(self, *, model: str, dims: int) -> tuple[int, int]:
        """Returns (matching_model_embedding_count, total_indexed_count)."""
        ...


class EmbeddingPort(Protocol):
    """Optional loopback-only embedding provider (must degrade cleanly when offline)."""

    model: str

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...


class SanitizerPort(Protocol):
    """Idempotent secret scrubber and post-scrub verification gate."""

    def scrub(self, text: str) -> ScrubResult: ...

    def has_secrets(self, text: str) -> bool: ...


class ClockPort(Protocol):
    """Injected deterministic clock."""

    def now(self) -> datetime: ...
