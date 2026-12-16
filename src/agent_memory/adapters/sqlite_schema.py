"""SQLite schema initialization, v0.1->v0.2 auto-migration, ACL prefilter, and row mapping."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from typing import Any

from agent_memory.domain import (
    AccessScope,
    DocumentMeta,
    StorageError,
    UsageStatsRow,
)

_TOKEN_RE = re.compile(r"[^\W_]+")

_V02_DOCUMENT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("pinned", "INTEGER NOT NULL DEFAULT 0"),
    ("status", "TEXT NOT NULL DEFAULT 'active'"),
    ("supersedes_json", "TEXT NOT NULL DEFAULT '[]'"),
    ("superseded_by", "TEXT NOT NULL DEFAULT ''"),
    ("code_refs_json", "TEXT NOT NULL DEFAULT '[]'"),
)

_SCHEMA_DDL = """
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
    schema_version INTEGER NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    supersedes_json TEXT NOT NULL DEFAULT '[]',
    superseded_by TEXT NOT NULL DEFAULT '',
    code_refs_json TEXT NOT NULL DEFAULT '[]'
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
CREATE TABLE IF NOT EXISTS usage_stats (
    uri TEXT PRIMARY KEY,
    inject_count INTEGER NOT NULL DEFAULT 0,
    fetch_count INTEGER NOT NULL DEFAULT 0,
    cite_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_usage_stats_last_used
    ON usage_stats(last_used_at DESC, uri ASC);
"""


def safe_fts_query(raw_query: str) -> str:
    """Convert raw user query into a safe quoted FTS5 OR query."""
    tokens = _TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    return " OR ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)


def scope_prefilter(scope: AccessScope, column: str = "d.uri") -> tuple[str, list[Any]]:
    """Build parameterized SQL scope prefilter using exact match and substr() only."""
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


def row_to_meta(row: sqlite3.Row) -> DocumentMeta:
    """Map a SQLite documents row into a frozen DocumentMeta."""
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
        pinned=bool(row["pinned"]),
        status=row["status"],
        supersedes=tuple(json.loads(row["supersedes_json"])),
        superseded_by=str(row["superseded_by"] or ""),
        code_refs=tuple(json.loads(row["code_refs_json"])),
    )


def row_to_usage_stats(row: sqlite3.Row) -> UsageStatsRow:
    """Map a SQLite usage_stats row into a frozen UsageStatsRow."""
    return UsageStatsRow(
        uri=row["uri"],
        inject_count=int(row["inject_count"]),
        fetch_count=int(row["fetch_count"]),
        cite_count=int(row["cite_count"]),
        last_used_at=str(row["last_used_at"] or ""),
    )


def has_required_tags(meta: DocumentMeta, required: tuple[str, ...]) -> bool:
    """Return True iff meta.tags contains every required tag."""
    return not required or set(required).issubset(set(meta.tags))


def _migrate_v01_documents(conn: sqlite3.Connection) -> None:
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
    for col_name, col_ddl in _V02_DOCUMENT_COLUMNS:
        if col_name not in cols:
            conn.execute(f"ALTER TABLE documents ADD COLUMN {col_name} {col_ddl}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)")


def init_schema(conn: sqlite3.Connection) -> None:
    """Initialize WAL, tables, FTS5, usage_stats, and migrate v0.1 DBs in place."""
    conn.execute("PRAGMA busy_timeout=5000")
    for attempt in range(10):
        try:
            mode_row = conn.execute("PRAGMA journal_mode").fetchone()
            if not mode_row or str(mode_row[0]).lower() != "wal":
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript(_SCHEMA_DDL)
            _migrate_v01_documents(conn)
            return
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "fts5" in msg or "no such module" in msg:
                raise StorageError(f"SQLite FTS5 extension is required: {exc}") from exc
            if "locked" in msg and attempt < 9:
                time.sleep(0.02)
                continue
            raise
