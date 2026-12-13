"""Tests for C3 (SQLite ACLs), C8 (FTS5/reindex/freshness), C9 (RRF/HTTP/security), and C10 (degradation)."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import socket
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from agent_memory.adapters.embedding_http import HttpEmbeddingClient
from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.sanitizer_regex import RegexSanitizer
from agent_memory.adapters.sqlite_index import SqliteSearchIndex
from agent_memory.domain import AccessScope, ValidationError
from agent_memory.services import MemoryService


class _FixedClock:
    def __init__(self) -> None:
        self.tick = 0

    def now(self) -> datetime:
        self.tick += 1
        return datetime(2026, 12, 13, 20, 0, min(self.tick, 59), tzinfo=timezone.utc)


def _start_stub_server(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


class SqliteAclAndFreshnessTests(unittest.TestCase):
    """C3 & C8: SQLite ACL pre-limit isolation, reindex resilience, mid-reindex concurrency, freshness."""

    def test_sqlite_index_forbids_like_and_glob(self) -> None:
        import ast

        src_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "agent_memory"
            / "adapters"
            / "sqlite_index.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    docstrings.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                self.assertIsNone(re.search(r"\b(LIKE|GLOB)\b", node.value, re.IGNORECASE))

    def test_pre_limit_acl_and_underscore_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            idx = SqliteSearchIndex(db)
            try:
                svc = MemoryService(MarkdownVaultStore(vault), idx, RegexSanitizer(), _FixedClock())
                admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

                # High-scoring unauthorized docs in sessions + underscore trap in myxnotes
                for i in range(3):
                    svc.put(
                        uri=f"memory://sessions/high-{i}",
                        kind="session",
                        title="Backoff retry backoff",
                        body="Backoff retry backoff algorithm.",
                        author="human:op",
                        scope=admin,
                    )
                svc.put(
                    uri="memory://my_notes/a",
                    kind="note",
                    title="My underscore note",
                    body="Backoff strategy for underscore scope.",
                    author="human:op",
                    scope=admin,
                )
                svc.put(
                    uri="memory://myxnotes/a",
                    kind="note",
                    title="My X note",
                    body="Backoff strategy for xnotes trap.",
                    author="human:op",
                    scope=admin,
                )
                svc.put(
                    uri="memory://notes/n1",
                    kind="note",
                    title="Note one",
                    body="Backoff design.",
                    author="human:op",
                    scope=admin,
                )
                svc.put(
                    uri="memory://notes/n2",
                    kind="note",
                    title="Note two",
                    body="Backoff jitter.",
                    author="human:op",
                    scope=admin,
                )

                notes_scope = AccessScope(read_scopes=("memory://notes/*",))
                res = svc.search(query="Backoff", scope=notes_scope, limit=2)
                self.assertEqual(len(res.hits), 2)
                self.assertTrue(all(h.claim_check.uri.startswith("memory://notes/") for h in res.hits))

                underscore_scope = AccessScope(read_scopes=("memory://my_notes/*",))
                u_search = svc.search(query="Backoff", scope=underscore_scope, limit=10)
                self.assertEqual([h.claim_check.uri for h in u_search.hits], ["memory://my_notes/a"])
                u_list = svc.list_documents(scope=underscore_scope, limit=10)
                self.assertEqual([m.uri for m in u_list], ["memory://my_notes/a"])
            finally:
                idx.close()

    def test_disposable_index_rebuild_traversal_and_hostile_fts_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            idx = SqliteSearchIndex(db)
            svc = MemoryService(MarkdownVaultStore(vault), idx, RegexSanitizer(), _FixedClock())
            admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            svc.put(
                uri="memory://notes/spec-123",
                kind="note",
                title="Retry backoff",
                body="Exponential backoff with jitter for memory://notes/spec-123.",
                author="human:op",
                scope=admin,
                tags=["http"],
            )

            # Dot-dirs & non-.md silently ignored
            (vault / ".obsidian").mkdir(parents=True, exist_ok=True)
            (vault / ".obsidian" / "workspace.md").write_text("# Ignore me", encoding="utf-8")
            (vault / ".git").mkdir(parents=True, exist_ok=True)
            (vault / ".git" / "COMMIT_EDITMSG.md").write_text("# Ignore", encoding="utf-8")
            (vault / "notes" / "diagram.png").write_bytes(b"\x89PNG")

            # Skipped-with-warning files
            (vault / "README.md").write_text("# Root readme", encoding="utf-8")
            (vault / "notes" / "My Note.md").write_text("# Bad spaces", encoding="utf-8")
            (vault / "notes" / "Café.md").write_text("# Non ascii", encoding="utf-8")
            (vault / "notes" / "mismatch.md").write_text("---\nuri: memory://notes/other\n---\n\nhi\n", encoding="utf-8")
            (vault / "notes" / "dup.md").write_text("---\ntitle: a\ntitle: b\n---\n\nhi\n", encoding="utf-8")
            (vault / "notes" / "unclosed.md").write_text("---\ntitle: a\n\nbody\n", encoding="utf-8")
            (vault / "notes" / "nested.md").write_text("---\nnested:\n  x: 1\n---\n\nhi\n", encoding="utf-8")
            os.symlink("../sessions/secret.md", vault / "notes" / "xsym.md")
            os.symlink(vault / "notes", vault / "linkeddir")

            # Valid hand-authored markdown without frontmatter
            hand = vault / "notes" / "hand-authored.md"
            hand_bytes = b"# Hand Authored Heading\n\nManual obsidian note.\n"
            hand.write_bytes(hand_bytes)
            os.utime(hand, (1_700_000_000, 1_700_000_000))

            # Delete SQLite files completely and rebuild
            idx.close()
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(db) + suffix)
                if p.exists():
                    p.unlink()

            idx2 = SqliteSearchIndex(db)
            try:
                svc2 = MemoryService(MarkdownVaultStore(vault), idx2, RegexSanitizer(), _FixedClock())
                report = svc2.reindex(scope=admin)
                self.assertEqual(report.indexed, 2)
                self.assertEqual(report.skipped, 9)
                self.assertEqual(len(report.warnings), 9)
                self.assertFalse(any(".obsidian" in w or ".git" in w or "diagram.png" in w for w in report.warnings))
                # Hand-authored file untouched on disk and has deterministic epoch sentinel
                self.assertEqual(hand.read_bytes(), hand_bytes)
                hand_doc = svc2.get(uri="memory://notes/hand-authored", scope=admin)
                self.assertEqual(hand_doc.meta.title, "Hand Authored Heading")
                self.assertEqual(hand_doc.meta.created_at, "1970-01-01T00:00:00Z")
                self.assertEqual(hand_doc.meta.updated_at, "1970-01-01T00:00:00Z")

                # Hostile FTS5 queries never raise
                for q in [
                    "memory://notes/spec-123",
                    "foo-bar",
                    '"unbalanced',
                    "AND OR NOT NEAR * ^ () :",
                    "---",
                    "",
                ]:
                    resp = svc2.search(query=q, scope=admin)
                    self.assertIsNotNone(resp)
            finally:
                idx2.close()

    def test_concurrent_search_mid_reindex_and_freshness_recomputation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            idx = SqliteSearchIndex(db)
            reader_idx = SqliteSearchIndex(db)
            try:
                store = MarkdownVaultStore(vault)
                svc = MemoryService(store, idx, RegexSanitizer(), _FixedClock())
                reader_svc = MemoryService(store, reader_idx, RegexSanitizer(), _FixedClock())
                admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

                r1 = svc.put(
                    uri="memory://notes/one",
                    kind="note",
                    title="Alpha token",
                    body="Alpha common query target.",
                    author="human:op",
                    scope=admin,
                )
                r2 = svc.put(
                    uri="memory://notes/two",
                    kind="note",
                    title="Beta token",
                    body="Beta common query target.",
                    author="human:op",
                    scope=admin,
                )

                # Tamper-then-search & list freshness
                one_path = vault / "notes" / "one.md"
                one_path.write_bytes(one_path.read_bytes() + b"\nOut-of-band edit.\n")
                tampered_sha = hashlib.sha256(one_path.read_bytes()).hexdigest()
                self.assertNotEqual(tampered_sha, r1.claim_check.sha256)

                search_after_tamper = svc.search(query="Alpha", scope=admin, limit=5)
                self.assertEqual(search_after_tamper.hits[0].claim_check.sha256, tampered_sha)
                # Claim-check emitted by search passes get(..., expected_sha256=...)
                got = svc.get(
                    uri="memory://notes/one",
                    scope=admin,
                    expected_sha256=search_after_tamper.hits[0].claim_check.sha256,
                )
                self.assertEqual(got.meta.sha256, tampered_sha)
                listed = svc.list_documents(scope=admin, limit=5)
                by_uri = {m.uri: m.sha256 for m in listed}
                self.assertEqual(by_uri["memory://notes/one"], tampered_sha)

                # Delete-then-search: put 3rd doc, delete 1st on disk, limit=2 still returns 2 live docs
                svc.put(
                    uri="memory://notes/three",
                    kind="note",
                    title="Gamma token",
                    body="Gamma common query target.",
                    author="human:op",
                    scope=admin,
                )
                one_path.unlink()
                live_search = svc.search(query="common", scope=admin, limit=2)
                self.assertEqual(len(live_search.hits), 2)
                self.assertNotIn("memory://notes/one", [h.claim_check.uri for h in live_search.hits])

                # Concurrent search mid-reindex: hold replace_all open after DELETE inside BEGIN IMMEDIATE
                in_tx = threading.Event()
                release_tx = threading.Event()
                orig_replace = idx.replace_all

                def _paused_replace_all(entries):
                    class _SlowSeq:
                        def __iter__(self_seq):
                            it = iter(entries)
                            first = next(it, None)
                            if first is not None:
                                yield first
                            in_tx.set()
                            release_tx.wait(timeout=5.0)
                            for rest in it:
                                yield rest

                    orig_replace(_SlowSeq())  # type: ignore[arg-type]

                idx.replace_all = _paused_replace_all  # type: ignore[method-assign]
                reader_results: list[int] = []

                def _run_reindex():
                    svc.reindex(scope=admin)

                t = threading.Thread(target=_run_reindex)
                t.start()
                self.assertTrue(in_tx.wait(timeout=5.0))
                mid_resp = reader_svc.search(query="common", scope=admin, limit=10)
                reader_results.append(len(mid_resp.hits))
                release_tx.set()
                t.join(timeout=5.0)
                self.assertEqual(reader_results, [2])
                self.assertEqual(r2.claim_check.uri, "memory://notes/two")
            finally:
                reader_idx.close()
                idx.close()


class LoopbackEmbeddingAndDegradationTests(unittest.TestCase):
    """C9 & C10: Loopback HTTP RRF, URL/redirect security, stale clearing, and offline circuit-breaker."""

    def test_urlparse_spoofing_and_302_redirect_blocked(self) -> None:
        bad_urls = [
            "http://example.com/v1/embeddings",
            "http://8.8.8.8:8080/v1/embeddings",
            "ftp://127.0.0.1:8080/v1/embeddings",
            "http://127.0.0.1@evil.example/v1/embeddings",
            "http://127.0.0.1.evil.example/v1/embeddings",
            "http://user:pass@127.0.0.1:8080/v1/embeddings",
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValidationError):
                    HttpEmbeddingClient(url, "test-model")

        # Redirect target server that MUST receive zero requests
        target_hits: list[str] = []

        class _TargetHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                target_hits.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data":[]}')

            def log_message(self, format, *args):
                return

        target_srv, _ = _start_stub_server(_TargetHandler)
        target_port = target_srv.server_address[1]

        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/v1/embeddings")
                self.end_headers()

            def log_message(self, format, *args):
                return

        redir_srv, _ = _start_stub_server(_RedirectHandler)
        try:
            client = HttpEmbeddingClient(
                f"http://127.0.0.1:{redir_srv.server_address[1]}/v1/embeddings",
                "test-model",
            )
            with self.assertRaises(ValidationError):
                client.embed(["hello"])
            self.assertEqual(target_hits, [])
        finally:
            redir_srv.shutdown()
            redir_srv.server_close()
            target_srv.shutdown()
            target_srv.server_close()

    def test_hybrid_rrf_model_coverage_and_stale_vector_clearing(self) -> None:
        def _vec_for(text: str) -> list[float]:
            low = text.lower()
            if "database" in low or "sqlite" in low:
                return [1.0, 0.0, 0.0]
            if "routing" in low or "bus" in low:
                return [0.0, 1.0, 0.0]
            return [0.0, 0.0, 1.0]

        class _EmbedHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                data = [{"index": i, "embedding": _vec_for(t)} for i, t in enumerate(req["input"])]
                body = json.dumps({"data": data}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        srv, _ = _start_stub_server(_EmbedHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/embeddings"
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            idx = SqliteSearchIndex(db)
            try:
                store = MarkdownVaultStore(vault)
                client_a = HttpEmbeddingClient(url, "model-a")
                svc_a = MemoryService(store, idx, RegexSanitizer(), _FixedClock(), embedder=client_a)
                admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

                svc_a.put(
                    uri="memory://notes/db",
                    kind="note",
                    title="SQLite WAL",
                    body="Database storage engine.",
                    author="human:op",
                    scope=admin,
                )
                svc_a.put(
                    uri="memory://notes/bus",
                    kind="note",
                    title="Envelope routing",
                    body="Bus messaging.",
                    author="human:op",
                    scope=admin,
                )

                resp = svc_a.search(query="sqlite", scope=admin, limit=5)
                self.assertEqual(resp.search_mode, "hybrid_rrf")
                self.assertFalse(resp.degraded)
                self.assertEqual(resp.vector_indexed_count, 2)
                self.assertEqual(resp.total_indexed_count, 2)
                self.assertEqual(resp.hits[0].claim_check.uri, "memory://notes/db")
                self.assertIsNotNone(resp.hits[0].vector_rank)

                # Model switch shows partial/zero coverage until reindex
                client_b = HttpEmbeddingClient(url, "model-b")
                svc_b = MemoryService(store, idx, RegexSanitizer(), _FixedClock(), embedder=client_b)
                resp_b = svc_b.search(query="sqlite", scope=admin, limit=5)
                self.assertEqual(resp_b.vector_indexed_count, 0)
                self.assertEqual(resp_b.total_indexed_count, 2)

                # Reindex updates coverage to 2/2 for model-b
                rep = svc_b.reindex(scope=admin)
                self.assertEqual(rep.embedding_status, "indexed")
                self.assertEqual(idx.coverage(model="model-b", dims=3), (2, 2))

                # Updating a doc while embedder is disabled clears its stale doc_embeddings row
                svc_offline = MemoryService(store, idx, RegexSanitizer(), _FixedClock(), embedder=None)
                put_off = svc_offline.put(
                    uri="memory://notes/db",
                    kind="note",
                    title="SQLite WAL v2",
                    body="Database storage engine updated offline.",
                    author="human:op",
                    scope=admin,
                )
                self.assertEqual(put_off.embedding_status, "disabled")
                self.assertEqual(idx.coverage(model="model-b", dims=3), (1, 2))
            finally:
                idx.close()
                srv.shutdown()
                srv.server_close()

    def test_offline_degradation_and_lock_free_reindex_circuit_breaker(self) -> None:
        # 1. Default unconfigured path makes zero socket calls
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            idx = SqliteSearchIndex(db)
            try:
                svc = MemoryService(MarkdownVaultStore(vault), idx, RegexSanitizer(), _FixedClock())
                admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
                with mock.patch("socket.socket", side_effect=AssertionError("unexpected socket")):
                    res = svc.put(
                        uri="memory://notes/offline",
                        kind="note",
                        title="Offline note",
                        body="Works cleanly offline.",
                        author="human:op",
                        scope=admin,
                    )
                    self.assertEqual(res.embedding_status, "disabled")
                    sresp = svc.search(query="offline", scope=admin)
                    self.assertEqual(sresp.search_mode, "bm25")
                    self.assertFalse(sresp.degraded)
            finally:
                idx.close()

        # 2. Unreachable port, HTTP 500, malformed JSON, and single 0.05s timeout
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]

        class _ErrHandler(http.server.BaseHTTPRequestHandler):
            mode = "500"

            def do_POST(self):
                if self.mode == "slow":
                    time.sleep(0.25)
                    return
                if self.mode == "badjson":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{not json")
                    return
                self.send_response(500)
                self.end_headers()

            def log_message(self, format, *args):
                return

        srv, _ = _start_stub_server(_ErrHandler)
        err_url = f"http://127.0.0.1:{srv.server_address[1]}/v1/embeddings"

        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            idx = SqliteSearchIndex(db)
            store = MarkdownVaultStore(vault)
            admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            try:
                # Seed 5 docs
                seed_svc = MemoryService(store, idx, RegexSanitizer(), _FixedClock())
                for i in range(5):
                    seed_svc.put(
                        uri=f"memory://notes/doc-{i}",
                        kind="note",
                        title=f"Resilience {i}",
                        body="Offline BM25 fallback test document.",
                        author="human:op",
                        scope=admin,
                    )

                for client in [
                    HttpEmbeddingClient(f"http://127.0.0.1:{dead_port}/v1/embeddings", "m"),
                    HttpEmbeddingClient(err_url, "m"),
                ]:
                    svc = MemoryService(store, idx, RegexSanitizer(), _FixedClock(), embedder=client)
                    sresp = svc.search(query="fallback", scope=admin)
                    self.assertEqual(sresp.search_mode, "bm25_fallback")
                    self.assertTrue(sresp.degraded)
                    self.assertEqual(len(sresp.hits), 5)

                _ErrHandler.mode = "badjson"
                svc_bad = MemoryService(
                    store,
                    idx,
                    RegexSanitizer(),
                    _FixedClock(),
                    embedder=HttpEmbeddingClient(err_url, "m"),
                )
                put_bad = svc_bad.put(
                    uri="memory://notes/doc-0",
                    kind="note",
                    title="Resilience 0",
                    body="Offline BM25 fallback test document.",
                    author="human:op",
                    scope=admin,
                )
                self.assertEqual(put_bad.embedding_status, "degraded")

                # Single bounded 0.05s timeout test + circuit-breaker + lock-free verification
                _ErrHandler.mode = "slow"
                base_client = HttpEmbeddingClient(err_url, "m", timeout_seconds=0.05)
                lock_held = False
                orig_lock = store.write_lock

                @contextmanager
                def _tracked_lock():
                    nonlocal lock_held
                    with orig_lock():
                        lock_held = True
                        try:
                            yield
                        finally:
                            lock_held = False

                store.write_lock = _tracked_lock  # type: ignore[method-assign]
                embed_calls: list[bool] = []

                class _SpyEmbedder:
                    model = "m"

                    def embed(self, texts):
                        embed_calls.append(lock_held)
                        return base_client.embed(texts)

                svc_timeout = MemoryService(
                    store,
                    idx,
                    RegexSanitizer(),
                    _FixedClock(),
                    embedder=_SpyEmbedder(),
                )
                rep = svc_timeout.reindex(scope=admin)
                self.assertEqual(rep.indexed, 5)
                self.assertEqual(rep.embedding_status, "degraded")
                self.assertEqual(len(embed_calls), 1)
                self.assertEqual(embed_calls, [False])
            finally:
                idx.close()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
