"""Disposable SQLite FTS5 BM25 + optional float32 vector search index."""

from __future__ import annotations

import json
import re
import sqlite3
import struct
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_memory.domain import (
    AccessScope,
    DocumentMeta,
    DocumentRecord,
    IndexEntry,
    StorageError,
    ValidationError,
    cosine_dot,
)

_TOKEN_RE = re.compile(r"[^\W_]+")


def _safe_fts_query(raw_query: str) -> str:
    tokens = _TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    return " OR ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)


def _scope_prefilter(scope: AccessScope, column: str = "d.uri") -> tuple[str, list[Any]]:
    if "memory://*" in scope.read_scopes:
        return ("1 = 1", [])
    if not scope.read_scopes:
        return ("0 = 1", [])
    clauses: list[str] = []
    params: list[Any] = []
    for pattern in scope.read_scopes:
        if pattern.endswith("/*"):
            prefix = pattern[:-1]
            clauses.append(f"substr({column}, 1, ?) = ?")
            params.extend([len(prefix), prefix])
        else:
            clauses.append(f"{column} = ?")
            params.append(pattern)
    return (f"({' OR '.join(clauses)})", params)


def _row_to_meta(row: sqlite3.Row) -> DocumentMeta:
    return DocumentMeta(
        uri=row["uri"],
        kind=row["kind"],
        title=row["title"],
        tags=tuple(json.loads(row["tags_json"])),
        author=row["author"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        trace_id=row["trace_id"],
        envelope_id=row["envelope_id"],
        source_uris=tuple(json.loads(row["source_uris_json"])),
        sha256=row["sha256"],
        size_bytes=int(row["size_bytes"]),
        schema_version=int(row["schema_version"]),
    )


def _has_required_tags(meta: DocumentMeta, required: tuple[str, ...]) -> bool:
    return not required or set(required).issubset(set(meta.tags))


class SqliteSearchIndex:
    """Implements SearchIndexPort over SQLite WAL + FTS5 without SQL LIKE/GLOB ACLs."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(
                str(db_path),
                timeout=5.0,
                isolation_level=None,
                check_same_thread=False,
            )
            self._conn.row_factory = sqlite3.Row
            self._init_schema()
        except sqlite3.Error as exc:
            raise StorageError(f"Failed initializing SQLite index at {db_path.name}: {exc}") from exc

    def _init_schema(self) -> None:
        self._conn.execute("PRAGMA busy_timeout=5000")
        for attempt in range(10):
            try:
                mode_row = self._conn.execute("PRAGMA journal_mode").fetchone()
                if not mode_row or str(mode_row[0]).lower() != "wal":
                    self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        uri TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        title TEXT NOT NULL,
                        tags_json TEXT NOT NULL,
                        author TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        trace_id TEXT NOT NULL,
                        envelope_id TEXT NOT NULL,
                        source_uris_json TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL,
                        schema_version INTEGER NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_documents_updated_uri
                        ON documents(updated_at DESC, uri ASC);
                    CREATE INDEX IF NOT EXISTS idx_documents_ns_kind
                        ON documents(namespace, kind);
                    CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                        uri UNINDEXED,
                        title,
                        tags,
                        body,
                        tokenize='unicode61'
                    );
                    CREATE TABLE IF NOT EXISTS doc_embeddings (
                        uri TEXT PRIMARY KEY REFERENCES documents(uri) ON DELETE CASCADE,
                        model TEXT NOT NULL,
                        dims INTEGER NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        vector_blob BLOB NOT NULL
                    );
                    """
                )
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "fts5" in msg or "no such module" in msg:
                    raise StorageError(f"SQLite FTS5 extension is required: {exc}") from exc
                if "locked" in msg and attempt < 9:
                    time.sleep(0.02)
                    continue
                raise

    def close(self) -> None:
        self._conn.close()

    def _insert_doc(
        self,
        doc: DocumentRecord,
        embedding: tuple[float, ...] | None,
        embedding_model: str,
    ) -> None:
        meta = doc.meta
        namespace = meta.uri[len("memory://") :].split("/", 1)[0]
        self._conn.execute(
            """
            INSERT OR REPLACE INTO documents (
                uri, namespace, kind, title, tags_json, author,
                created_at, updated_at, trace_id, envelope_id,
                source_uris_json, sha256, size_bytes, schema_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta.uri,
                namespace,
                meta.kind,
                meta.title,
                json.dumps(list(meta.tags)),
                meta.author,
                meta.created_at,
                meta.updated_at,
                meta.trace_id,
                meta.envelope_id,
                json.dumps(list(meta.source_uris)),
                meta.sha256,
                meta.size_bytes,
                meta.schema_version,
            ),
        )
        self._conn.execute("DELETE FROM docs_fts WHERE uri = ?", (meta.uri,))
        self._conn.execute(
            "INSERT INTO docs_fts (uri, title, tags, body) VALUES (?, ?, ?, ?)",
            (meta.uri, meta.title, " ".join(meta.tags), doc.body),
        )
        if embedding is not None:
            dims = len(embedding)
            blob = struct.pack(f"<{dims}f", *embedding)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO doc_embeddings (
                    uri, model, dims, content_sha256, vector_blob
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (meta.uri, embedding_model, dims, meta.sha256, blob),
            )
        else:
            self._conn.execute("DELETE FROM doc_embeddings WHERE uri = ?", (meta.uri,))

    def upsert(
        self,
        doc: DocumentRecord,
        *,
        embedding: tuple[float, ...] | None = None,
        embedding_model: str = "",
    ) -> None:
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_doc(doc, embedding, embedding_model)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite upsert failed for {doc.meta.uri}: {exc}") from exc

    def delete(self, uri: str) -> None:
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM doc_embeddings WHERE uri = ?", (uri,))
                self._conn.execute("DELETE FROM docs_fts WHERE uri = ?", (uri,))
                self._conn.execute("DELETE FROM documents WHERE uri = ?", (uri,))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite delete failed for {uri}: {exc}") from exc

    def replace_all(self, entries: Sequence[IndexEntry]) -> None:
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM doc_embeddings")
                self._conn.execute("DELETE FROM docs_fts")
                self._conn.execute("DELETE FROM documents")
                for entry in entries:
                    self._insert_doc(entry.doc, entry.embedding, entry.embedding_model)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite atomic replace_all failed: {exc}") from exc

    def search_bm25(
        self,
        *,
        query: str,
        scope: AccessScope,
        limit: int,
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
    ) -> list[tuple[DocumentMeta, str, float]]:
        fts_query = _safe_fts_query(query)
        if not fts_query or not scope.read_scopes:
            return []
        scope_sql, scope_params = _scope_prefilter(scope, "d.uri")
        where_parts = ["docs_fts MATCH ?", scope_sql]
        params: list[Any] = [fts_query, *scope_params]
        if namespace is not None:
            where_parts.append("d.namespace = ?")
            params.append(namespace)
        if kind is not None:
            where_parts.append("d.kind = ?")
            params.append(kind)

        sql = f"""
            SELECT
                d.*,
                snippet(docs_fts, 3, '[', ']', '...', 16) AS hit_snippet,
                bm25(docs_fts, 0.0, 2.0, 1.5, 1.0) AS rank_score
            FROM docs_fts
            JOIN documents d ON d.uri = docs_fts.uri
            WHERE {' AND '.join(where_parts)}
            ORDER BY rank_score ASC, d.uri ASC
        """
        results: list[tuple[DocumentMeta, str, float]] = []
        try:
            cursor = self._conn.execute(sql, params)
            for row in cursor:
                meta = _row_to_meta(row)
                if not scope.can_read(meta.uri) or not _has_required_tags(meta, tags):
                    continue
                results.append((meta, str(row["hit_snippet"] or ""), -float(row["rank_score"])))
                if len(results) >= limit:
                    break
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite BM25 search failed: {exc}") from exc
        return results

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
    ) -> list[tuple[DocumentMeta, float]]:
        if not scope.read_scopes or not query_vector:
            return []
        dims = len(query_vector)
        scope_sql, scope_params = _scope_prefilter(scope, "d.uri")
        where_parts = [
            "e.content_sha256 = d.sha256",
            "e.model = ?",
            "e.dims = ?",
            scope_sql,
        ]
        params: list[Any] = [model, dims, *scope_params]
        if namespace is not None:
            where_parts.append("d.namespace = ?")
            params.append(namespace)
        if kind is not None:
            where_parts.append("d.kind = ?")
            params.append(kind)

        sql = f"""
            SELECT d.*, e.vector_blob
            FROM doc_embeddings e
            JOIN documents d ON d.uri = e.uri
            WHERE {' AND '.join(where_parts)}
        """
        scored: list[tuple[DocumentMeta, float]] = []
        try:
            cursor = self._conn.execute(sql, params)
            for row in cursor:
                meta = _row_to_meta(row)
                if not scope.can_read(meta.uri) or not _has_required_tags(meta, tags):
                    continue
                blob = bytes(row["vector_blob"])
                if len(blob) != dims * 4:
                    continue
                vec = struct.unpack(f"<{dims}f", blob)
                try:
                    sim = cosine_dot(query_vector, vec)
                except ValidationError:
                    continue
                scored.append((meta, sim))
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite vector search failed: {exc}") from exc
        scored.sort(key=lambda item: (-item[1], item[0].uri))
        return scored[:limit]

    def list_documents(
        self,
        *,
        scope: AccessScope,
        namespace: str | None = None,
        kind: str | None = None,
        tags: tuple[str, ...] = (),
        limit: int = 50,
    ) -> list[DocumentMeta]:
        if not scope.read_scopes:
            return []
        scope_sql, scope_params = _scope_prefilter(scope, "d.uri")
        where_parts = [scope_sql]
        params: list[Any] = list(scope_params)
        if namespace is not None:
            where_parts.append("d.namespace = ?")
            params.append(namespace)
        if kind is not None:
            where_parts.append("d.kind = ?")
            params.append(kind)
        sql = f"""
            SELECT d.*
            FROM documents d
            WHERE {' AND '.join(where_parts)}
            ORDER BY d.updated_at DESC, d.uri ASC
        """
        items: list[DocumentMeta] = []
        try:
            for row in self._conn.execute(sql, params):
                meta = _row_to_meta(row)
                if not scope.can_read(meta.uri) or not _has_required_tags(meta, tags):
                    continue
                items.append(meta)
                if len(items) >= limit:
                    break
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite list_documents failed: {exc}") from exc
        return items

    def coverage(self, *, model: str, dims: int) -> tuple[int, int]:
        try:
            total = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            if not model:
                return (0, total)
            if dims > 0:
                vec_count = int(
                    self._conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM doc_embeddings e
                        JOIN documents d ON d.uri = e.uri
                        WHERE e.content_sha256 = d.sha256 AND e.model = ? AND e.dims = ?
                        """,
                        (model, dims),
                    ).fetchone()[0]
                )
            else:
                vec_count = int(
                    self._conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM doc_embeddings e
                        JOIN documents d ON d.uri = e.uri
                        WHERE e.content_sha256 = d.sha256 AND e.model = ?
                        """,
                        (model,),
                    ).fetchone()[0]
                )
            return (vec_count, total)
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite coverage query failed: {exc}") from exc
