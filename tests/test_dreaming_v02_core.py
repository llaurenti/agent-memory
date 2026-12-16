"""Tests for agent-memory v0.2 core: domain, frontmatter, INDEX.md, SQLite migration/status/usage_stats, and JsonlUsageLog."""

from __future__ import annotations

import ast
import os
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent_memory.adapters.frontmatter import (
    parse_markdown_document,
    serialize_markdown_document,
)
from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.sqlite_index import SqliteSearchIndex
from agent_memory.adapters.usage_log import JsonlUsageLog
from agent_memory.domain import (
    DEFAULT_INDEX_CAP_BYTES,
    DEFAULT_INDEX_CAP_LINES,
    AccessScope,
    DocumentMeta,
    DocumentRecord,
    ReindexReport,
    UsageEvent,
    UsageStatsRow,
    ValidationError,
    parse_memory_uri,
    render_namespace_index,
    validate_code_ref,
    validate_non_negative_float,
    validate_status,
    validate_usage_op,
)


def _make_meta(
    uri: str,
    *,
    title: str = "Title",
    status: str = "active",
    pinned: bool = False,
    supersedes: tuple[str, ...] = (),
    superseded_by: str = "",
    code_refs: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
    updated_at: str = "2026-12-15T10:00:00Z",
    sha256: str = "a" * 64,
) -> DocumentMeta:
    return DocumentMeta(
        uri=uri,
        kind="note",
        title=title,
        tags=tags,
        author="cell:workstation/memory-curator",
        created_at="2026-12-15T09:00:00Z",
        updated_at=updated_at,
        sha256=sha256,
        size_bytes=128,
        pinned=pinned,
        status=status,  # type: ignore[arg-type]
        supersedes=supersedes,
        superseded_by=superseded_by,
        code_refs=code_refs,
    )


class DomainV02Tests(unittest.TestCase):
    """Domain v0.2 constants, validators, ACL namespace checks, and render_namespace_index."""

    def test_validators_and_defaults(self) -> None:
        self.assertEqual(DEFAULT_INDEX_CAP_LINES, 150)
        self.assertEqual(DEFAULT_INDEX_CAP_BYTES, 8192)

        self.assertEqual(validate_status("active"), "active")
        self.assertEqual(validate_status("superseded"), "superseded")
        for bad in ("", "archived", "ACTIVE", 123):
            with self.assertRaises(ValidationError):
                validate_status(bad)  # type: ignore[arg-type]

        self.assertEqual(validate_usage_op("get"), "get")
        self.assertEqual(validate_usage_op("inject"), "inject")
        self.assertEqual(validate_usage_op("cite"), "cite")
        for bad in ("", "search", "put", None):
            with self.assertRaises(ValidationError):
                validate_usage_op(bad)  # type: ignore[arg-type]

        self.assertEqual(validate_non_negative_float(0), 0.0)
        self.assertEqual(validate_non_negative_float(1.25, "min_bm25"), 1.25)
        for bad_num in (-0.01, float("nan"), float("inf"), True, False, "1.0"):
            with self.assertRaises(ValidationError):
                validate_non_negative_float(bad_num, "min_bm25")  # type: ignore[arg-type]

        self.assertEqual(validate_code_ref("src/agent_memory/cli.py"), "src/agent_memory/cli.py")
        self.assertEqual(validate_code_ref(".github/workflows/ci.yml"), ".github/workflows/ci.yml")
        for bad_ref in (
            "",
            "   ",
            "/etc/passwd",
            "../secret.py",
            "src/../escape.py",
            "src/./dot.py",
            "src//double.py",
            "src\\win\\path.py",
            "src/bad\nline.py",
            "src/bad\x00nul.py",
            "a" * 257,
            42,
        ):
            with self.assertRaises(ValidationError, msg=f"Should reject {bad_ref!r}"):
                validate_code_ref(bad_ref)  # type: ignore[arg-type]

        report = ReindexReport(indexed=1, skipped=0, warnings=(), embedding_status="disabled")
        self.assertFalse(report.checked_only)
        self.assertEqual(report.indexes_written, ())
        self.assertEqual(report.usage_events_projected, 0)

    def test_can_read_namespace_fail_closed(self) -> None:
        self.assertTrue(AccessScope(read_scopes=("memory://*",)).can_read_namespace("notes"))
        self.assertTrue(AccessScope(read_scopes=("memory://notes/*",)).can_read_namespace("notes"))
        self.assertFalse(AccessScope(read_scopes=("memory://notes/*",)).can_read_namespace("sessions"))
        self.assertFalse(AccessScope(read_scopes=("memory://notes/only-one",)).can_read_namespace("notes"))
        self.assertFalse(AccessScope(read_scopes=("memory://notes/sub/*",)).can_read_namespace("notes"))
        self.assertFalse(AccessScope().can_read_namespace("notes"))
        with self.assertRaises(ValidationError):
            AccessScope(read_scopes=("memory://*",)).can_read_namespace("Bad/Namespace")

    def test_render_namespace_index_sorting_filtering_and_line_byte_caps(self) -> None:
        docs = [
            _make_meta("memory://notes/zeta", title="Zeta note"),
            _make_meta("memory://notes/alpha", title="Alpha note", pinned=True, tags=("core",)),
            _make_meta("memory://notes/old", title="Old note", status="superseded", superseded_by="memory://notes/alpha"),
            _make_meta("memory://sessions/other", title="Other ns"),
        ]
        content, overflow = render_namespace_index("notes", docs)
        self.assertEqual(overflow, 0)
        self.assertNotIn("<!-- OVERFLOW:", content)
        self.assertNotIn("old", content)
        self.assertNotIn("sessions/other", content)
        self.assertLess(content.index("alpha"), content.index("zeta"))
        self.assertIn("[pinned]", content)

        # Line cap test
        many_docs = [_make_meta(f"memory://notes/doc-{i:03d}", title=f"Note {i}") for i in range(20)]
        capped_lines, ov_lines = render_namespace_index("notes", many_docs, max_lines=6, max_bytes=8192)
        self.assertGreater(ov_lines, 0)
        self.assertLessEqual(len(capped_lines.splitlines()), 6)
        self.assertLessEqual(len(capped_lines.encode("utf-8")), 8192)
        self.assertIn(f"<!-- OVERFLOW: {ov_lines} more active notes; use agent-memory search -->", capped_lines)

        # Byte cap test with multi-byte UTF-8 titles
        utf8_docs = [
            _make_meta(f"memory://notes/u-{i:02d}", title="日本語タイトル " + ("é" * 30))
            for i in range(10)
        ]
        capped_bytes, ov_bytes = render_namespace_index("notes", utf8_docs, max_lines=150, max_bytes=260)
        self.assertGreater(ov_bytes, 0)
        self.assertLessEqual(len(capped_bytes.encode("utf-8")), 260)
        self.assertLessEqual(len(capped_bytes.splitlines()), 150)
        self.assertIn(f"<!-- OVERFLOW: {ov_bytes} more active notes; use agent-memory search -->", capped_bytes)


class FrontmatterV02Tests(unittest.TestCase):
    """v0.2 flat frontmatter parsing, serialization order, and superseded_by invariants."""

    def test_roundtrip_and_canonical_order(self) -> None:
        uri = parse_memory_uri("memory://notes/v2-rule")
        meta = _make_meta(
            uri.raw,
            title="Use worktree reads",
            pinned=True,
            status="superseded",
            supersedes=("memory://notes/v1-rule",),
            superseded_by="memory://notes/v3-rule",
            code_refs=("scripts/mesh_runner.py", "agents/dev/PLAYBOOK.md"),
            tags=("sandbox",),
        )
        doc = DocumentRecord(meta=meta, body="Body text.\n")
        raw = serialize_markdown_document(doc)
        text = raw.decode("utf-8")

        expected_order = [
            "schema_version: 1",
            "uri: memory://notes/v2-rule",
            "pinned: true",
            "status: superseded",
            "supersedes:\n  - memory://notes/v1-rule",
            "superseded_by: memory://notes/v3-rule",
            "code_refs:\n  - agents/dev/PLAYBOOK.md\n  - scripts/mesh_runner.py",
        ]
        pos = 0
        for fragment in expected_order:
            idx = text.find(fragment, pos)
            self.assertNotEqual(idx, -1, f"Missing or out-of-order: {fragment}\n{text}")
            pos = idx + len(fragment)

        parsed = parse_markdown_document(raw, uri)
        self.assertTrue(parsed.meta.pinned)
        self.assertEqual(parsed.meta.status, "superseded")
        self.assertEqual(parsed.meta.supersedes, ("memory://notes/v1-rule",))
        self.assertEqual(parsed.meta.superseded_by, "memory://notes/v3-rule")
        self.assertEqual(parsed.meta.code_refs, ("agents/dev/PLAYBOOK.md", "scripts/mesh_runner.py"))
        self.assertEqual(parsed.extra_frontmatter, ())

    def test_rejects_superseded_by_when_active_or_invalid(self) -> None:
        uri = parse_memory_uri("memory://notes/bad")
        bad_active = (
            b"---\n"
            b"uri: memory://notes/bad\n"
            b"status: active\n"
            b"superseded_by: memory://notes/newer\n"
            b"---\n\nbody\n"
        )
        with self.assertRaises(ValidationError):
            parse_markdown_document(bad_active, uri)

        bad_uri = (
            b"---\n"
            b"uri: memory://notes/bad\n"
            b"status: superseded\n"
            b"superseded_by: not-a-memory-uri\n"
            b"---\n\nbody\n"
        )
        with self.assertRaises(ValidationError):
            parse_markdown_document(bad_uri, uri)

        bad_doc = DocumentRecord(
            meta=_make_meta(uri.raw, status="active", superseded_by="memory://notes/newer"),
            body="body\n",
        )
        with self.assertRaises(ValidationError):
            serialize_markdown_document(bad_doc)


class MarkdownStoreIndexTests(unittest.TestCase):
    """INDEX.md skipping in iter_documents and symlink-safe read/write_namespace_index."""

    def test_index_write_read_skip_and_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)

            self.assertIsNone(store.read_namespace_index("notes"))

            doc = DocumentRecord(meta=_make_meta("memory://notes/alpha", title="Alpha"), body="Hello.\n")
            store.write_document(doc)
            store.write_namespace_index("notes", "# notes Index\n\n- [alpha](alpha.md) — Alpha\n")

            loaded = store.read_namespace_index("notes")
            self.assertIn("Alpha", loaded or "")
            leftover_tmps = [p.name for p in (vault / "notes").iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftover_tmps, [])

            # iter_documents must skip notes/INDEX.md with zero warnings
            docs_seen: list[str] = []
            warnings: list[str] = []
            for item in store.iter_documents():
                if isinstance(item[0], str) and item[0] == "warning":
                    warnings.append(item[1])
                else:
                    docs_seen.append(item[0].meta.uri)
            self.assertEqual(docs_seen, ["memory://notes/alpha"])
            self.assertEqual(warnings, [])

            # Symlinked INDEX.md must fail closed on both read and write
            outside = Path(tmp) / "outside.md"
            outside.write_text("secret", encoding="utf-8")
            (vault / "sessions").mkdir(parents=True, exist_ok=True)
            os.symlink(outside, vault / "sessions" / "INDEX.md")
            with self.assertRaises(ValidationError):
                store.read_namespace_index("sessions")
            with self.assertRaises(ValidationError):
                store.write_namespace_index("sessions", "# sessions Index\n")


class SqliteV02Tests(unittest.TestCase):
    """SQLite status filtering, v0.1 auto-migration, usage_stats ACLs, and zero LIKE/GLOB."""

    def test_zero_like_or_glob_in_sqlite_modules(self) -> None:
        adapters_dir = Path(__file__).resolve().parents[1] / "src" / "agent_memory" / "adapters"
        for fname in ("sqlite_index.py", "sqlite_schema.py"):
            tree = ast.parse((adapters_dir / fname).read_text(encoding="utf-8"))
            docstrings: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                        docstrings.add(id(node.body[0].value))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                    self.assertIsNone(re.search(r"\b(LIKE|GLOB)\b", node.value, re.IGNORECASE), fname)

    def test_status_filtering_for_bm25_vectors_and_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx = SqliteSearchIndex(Path(tmp) / "index.sqlite")
            try:
                active_doc = DocumentRecord(
                    meta=_make_meta("memory://notes/v2", title="Podman sandbox", status="active", sha256="2" * 64),
                    body="Use rootless podman sandbox.",
                )
                old_doc = DocumentRecord(
                    meta=_make_meta(
                        "memory://notes/v1",
                        title="Podman sandbox old",
                        status="superseded",
                        superseded_by="memory://notes/v2",
                        sha256="1" * 64,
                    ),
                    body="Old docker podman sandbox.",
                )
                idx.upsert(active_doc, embedding=(1.0, 0.0), embedding_model="m1")
                idx.upsert(old_doc, embedding=(1.0, 0.0), embedding_model="m1")

                scope = AccessScope(read_scopes=("memory://*",))
                bm25_default = idx.search_bm25(query="podman", scope=scope, limit=10)
                self.assertEqual([m.uri for m, _, _ in bm25_default], ["memory://notes/v2"])
                bm25_all = idx.search_bm25(query="podman", scope=scope, limit=10, include_superseded=True)
                self.assertEqual(sorted(m.uri for m, _, _ in bm25_all), ["memory://notes/v1", "memory://notes/v2"])

                vec_default = idx.search_vectors(query_vector=(1.0, 0.0), model="m1", scope=scope, limit=10)
                self.assertEqual([m.uri for m, _ in vec_default], ["memory://notes/v2"])
                vec_all = idx.search_vectors(
                    query_vector=(1.0, 0.0), model="m1", scope=scope, limit=10, include_superseded=True
                )
                self.assertEqual(sorted(m.uri for m, _ in vec_all), ["memory://notes/v1", "memory://notes/v2"])

                list_default = idx.list_documents(scope=scope, limit=10)
                self.assertEqual([m.uri for m in list_default], ["memory://notes/v2"])
                list_all = idx.list_documents(scope=scope, limit=10, include_superseded=True)
                self.assertEqual(sorted(m.uri for m in list_all), ["memory://notes/v1", "memory://notes/v2"])
            finally:
                idx.close()

    def test_v01_database_auto_migrates_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v01.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE documents (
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
                INSERT INTO documents VALUES (
                    'memory://notes/legacy', 'notes', 'note', 'Legacy note', '[]',
                    'human:op', '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z',
                    '', '', '[]', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 42, 1
                );
                """
            )
            conn.commit()
            conn.close()

            idx = SqliteSearchIndex(db_path)
            try:
                scope = AccessScope(read_scopes=("memory://*",))
                listed = idx.list_documents(scope=scope, limit=10)
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0].uri, "memory://notes/legacy")
                self.assertEqual(listed[0].status, "active")
                self.assertFalse(listed[0].pinned)
                self.assertEqual(listed[0].code_refs, ())
            finally:
                idx.close()

    def test_usage_stats_replace_and_acl_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            idx = SqliteSearchIndex(Path(tmp) / "index.sqlite")
            try:
                rows = [
                    UsageStatsRow("memory://my_notes/a", 12, 1, 0, "2026-12-15T12:00:00Z"),
                    UsageStatsRow("memory://myxnotes/a", 20, 5, 2, "2026-12-15T13:00:00Z"),
                    UsageStatsRow("memory://notes/b", 3, 2, 1, "2026-12-15T11:00:00Z"),
                ]
                idx.replace_usage_stats(rows)

                u_scope = AccessScope(read_scopes=("memory://my_notes/*",))
                res = idx.query_usage_stats(scope=u_scope, limit=10)
                self.assertEqual([r.uri for r in res], ["memory://my_notes/a"])
                self.assertEqual(res[0].inject_count, 12)

                empty_res = idx.query_usage_stats(scope=AccessScope(), limit=10)
                self.assertEqual(empty_res, [])
            finally:
                idx.close()


class JsonlUsageLogTests(unittest.TestCase):
    """JsonlUsageLog vault containment, append/iter/aggregate, malformed trailing line, and symlink rejection."""

    def test_rejects_paths_inside_vault_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            vault.mkdir()
            with self.assertRaises(ValidationError):
                JsonlUsageLog(vault / "usage.jsonl", vault_root=vault)
            with self.assertRaises(ValidationError):
                JsonlUsageLog(vault / "sub" / "usage.jsonl", vault_root=vault)

    def test_append_aggregate_and_malformed_trailing_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            vault.mkdir()
            log_path = Path(tmp) / "var" / "usage.jsonl"
            log = JsonlUsageLog(log_path, vault_root=vault)

            self.assertEqual(list(log.iter_events()), [])
            self.assertEqual(log.aggregate(), [])

            log.append(UsageEvent("2026-12-15T10:00:00Z", "inject", "memory://notes/a", "cell:w/planner", "trc_1"))
            log.append(UsageEvent("2026-12-15T10:05:00Z", "get", "memory://notes/a", "cell:w/planner", "trc_1"))
            log.append(UsageEvent("2026-12-15T10:06:00Z", "cite", "memory://notes/a", "cell:w/planner", "trc_1"))
            log.append(UsageEvent("2026-12-15T09:00:00Z", "inject", "memory://notes/b", "human:op"))

            # Append a simulated torn/malformed trailing line
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write('{"ts":"2026-12-15T11:00:00Z","op":"get","uri":')

            events = list(log.iter_events())
            self.assertEqual(len(events), 4)
            stats = log.aggregate()
            self.assertEqual(
                stats,
                [
                    UsageStatsRow("memory://notes/a", 1, 1, 1, "2026-12-15T10:06:00Z"),
                    UsageStatsRow("memory://notes/b", 1, 0, 0, "2026-12-15T09:00:00Z"),
                ],
            )

            # Symlinked usage log file must be rejected
            sym_path = Path(tmp) / "var" / "link.jsonl"
            os.symlink(log_path, sym_path)
            sym_log = JsonlUsageLog(sym_path, vault_root=vault)
            with self.assertRaises(ValidationError):
                sym_log.append(UsageEvent("2026-12-15T12:00:00Z", "get", "memory://notes/a", "human:op"))
            with self.assertRaises(ValidationError):
                list(sym_log.iter_events())


if __name__ == "__main__":
    unittest.main()
