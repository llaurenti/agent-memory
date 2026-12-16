"""Disposable SQLite FTS5 BM25 + optional float32 vector search index."""

from __future__ import annotations

import json
import sqlite3
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_memory.adapters.sqlite_schema import (
    has_required_tags,
    init_schema,
    row_to_meta,
    row_to_usage_stats,
    safe_fts_query,
    scope_prefilter,
)
from agent_memory.domain import (
    AccessScope,
    DocumentMeta,
    DocumentRecord,
    IndexEntry,
    StorageError,
    UsageStatsRow,
    ValidationError,
    cosine_dot,
)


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
            init_schema(self._conn)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed initializing SQLite index at {db_path.name}: {exc}") from exc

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
                source_uris_json, sha256, size_bytes, schema_version,
                pinned, status, supersedes_json, superseded_by, code_refs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                1 if meta.pinned else 0,
                meta.status,
                json.dumps(list(meta.supersedes)),
                meta.superseded_by,
                json.dumps(list(meta.code_refs)),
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
        include_superseded: bool = False,
    ) -> list[tuple[DocumentMeta, str, float]]:
        fts_query = safe_fts_query(query)
        if not fts_query or not scope.read_scopes:
            return []
        scope_sql, scope_params = scope_prefilter(scope, "d.uri")
        where_parts = ["docs_fts MATCH ?", scope_sql]
        params: list[Any] = [fts_query, *scope_params]
        if not include_superseded:
            where_parts.append("d.status = 'active'")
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
                meta = row_to_meta(row)
                if not scope.can_read(meta.uri) or not has_required_tags(meta, tags):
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
        include_superseded: bool = False,
    ) -> list[tuple[DocumentMeta, float]]:
        if not scope.read_scopes or not query_vector:
            return []
        dims = len(query_vector)
        scope_sql, scope_params = scope_prefilter(scope, "d.uri")
        where_parts = [
            "e.content_sha256 = d.sha256",
            "e.model = ?",
            "e.dims = ?",
            scope_sql,
        ]
        params: list[Any] = [model, dims, *scope_params]
        if not include_superseded:
            where_parts.append("d.status = 'active'")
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
                meta = row_to_meta(row)
                if not scope.can_read(meta.uri) or not has_required_tags(meta, tags):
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
        include_superseded: bool = False,
    ) -> list[DocumentMeta]:
        if not scope.read_scopes:
            return []
        scope_sql, scope_params = scope_prefilter(scope, "d.uri")
        where_parts = [scope_sql]
        params: list[Any] = list(scope_params)
        if not include_superseded:
            where_parts.append("d.status = 'active'")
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
                meta = row_to_meta(row)
                if not scope.can_read(meta.uri) or not has_required_tags(meta, tags):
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

    def replace_usage_stats(self, rows: Sequence[UsageStatsRow]) -> None:
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM usage_stats")
                for row in rows:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO usage_stats (
                            uri, inject_count, fetch_count, cite_count, last_used_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            row.uri,
                            int(row.inject_count),
                            int(row.fetch_count),
                            int(row.cite_count),
                            row.last_used_at,
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite replace_usage_stats failed: {exc}") from exc

    def query_usage_stats(
        self,
        *,
        scope: AccessScope,
        limit: int = 50,
    ) -> list[UsageStatsRow]:
        if not scope.read_scopes or limit <= 0:
            return []
        scope_sql, scope_params = scope_prefilter(scope, "u.uri")
        sql = f"""
            SELECT u.*
            FROM usage_stats u
            WHERE {scope_sql}
            ORDER BY (u.inject_count + u.fetch_count + u.cite_count) DESC, u.last_used_at DESC, u.uri ASC
        """
        results: list[UsageStatsRow] = []
        try:
            for row in self._conn.execute(sql, scope_params):
                stats_row = row_to_usage_stats(row)
                if not scope.can_read(stats_row.uri):
                    continue
                results.append(stats_row)
                if len(results) >= limit:
                    break
        except sqlite3.Error as exc:
            raise StorageError(f"SQLite query_usage_stats failed: {exc}") from exc
        return results
