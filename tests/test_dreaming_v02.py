"""Tests for agent-memory v0.2 dreaming contracts: MD-1, MD-2, MD-3, and MD-9."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.sanitizer_regex import RegexSanitizer
from agent_memory.adapters.sqlite_index import SqliteSearchIndex
from agent_memory.adapters.usage_log import JsonlUsageLog
from agent_memory.domain import (
    AccessDeniedError,
    AccessScope,
    DocumentNotFoundError,
    ValidationError,
)
from agent_memory.services import MemoryService

_PILLAR_ROOT = Path(__file__).resolve().parents[1]
_BIN_PATH = _PILLAR_ROOT / "bin" / "agent-memory"


class _FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)

    def now(self) -> datetime:
        current = self._now
        self._now = self._now + timedelta(seconds=1)
        return current


class _StubEmbedder:
    """Deterministic local stub embedder mapping keywords to unit basis vectors."""

    model = "stub-embed-v1"

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        out: list[tuple[float, ...]] = []
        for text in texts:
            low = text.lower()
            v0 = 1.0 if ("podman" in low or "rootless" in low or "sandbox" in low) else 0.01
            v1 = 1.0 if ("sqlite" in low or "fts5" in low or "bm25" in low) else 0.01
            v2 = 1.0 if ("cooking" in low or "pasta" in low or "recipe" in low) else 0.01
            v3 = 1.0 if ("fencing" in low or "bus" in low or "lease" in low) else 0.01
            out.append((v0, v1, v2, v3))
        return out


class DreamingV02ServiceTests(unittest.TestCase):
    """Service-layer verification of MD-1, MD-2, MD-3, and MD-9."""

    def _make_service(
        self,
        tmp: str,
        *,
        embedder: _StubEmbedder | None = None,
        with_usage_log: bool = True,
    ) -> tuple[MemoryService, Path, Path, Path]:
        root = Path(tmp)
        vault = root / "var" / "vault"
        index_path = root / "var" / "index.sqlite"
        usage_path = root / "var" / "usage.jsonl"
        store = MarkdownVaultStore(vault)
        index = SqliteSearchIndex(index_path)
        self.addCleanup(index.close)
        usage_log = JsonlUsageLog(usage_path, vault_root=vault) if with_usage_log else None
        svc = MemoryService(
            store,
            index,
            RegexSanitizer(),
            _FakeClock(),
            embedder=embedder,
            usage_log=usage_log,
        )
        return svc, vault, index_path, usage_path

    def test_md1_superseded_filter_and_claim_check_get(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc, _, _, _ = self._make_service(tmp)
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            # Reject superseded_by when status is active
            with self.assertRaises(ValidationError):
                svc.put(
                    uri="memory://notes/invalid-sup",
                    kind="note",
                    title="Invalid",
                    body="Body",
                    author="human:operator",
                    scope=scope,
                    status="active",
                    superseded_by="memory://notes/v2",
                )

            # Put v1 active, then supersede v1 with v2
            r_v1 = svc.put(
                uri="memory://notes/sandbox-runtime-v1",
                kind="decision",
                title="Sandbox runtime uses docker_sandbox",
                body="Use docker_sandbox for executor isolation.",
                author="cell:ws/memory-curator",
                scope=scope,
                tags=("sandbox",),
                code_refs=("scripts/mesh_runner.py",),
            )
            r_v2 = svc.put(
                uri="memory://notes/sandbox-runtime-v2",
                kind="decision",
                title="Sandbox runtime uses rootless podman",
                body="Replaced docker_sandbox with rootless podman for executor isolation.",
                author="cell:ws/memory-curator",
                scope=scope,
                tags=("sandbox",),
                pinned=True,
                supersedes=("memory://notes/sandbox-runtime-v1",),
                code_refs=("scripts/mesh_runner.py", "agent-harness/src/agent_harness/services.py"),
            )
            r_v1_sup = svc.put(
                uri="memory://notes/sandbox-runtime-v1",
                kind="decision",
                title="Sandbox runtime uses docker_sandbox",
                body="Use docker_sandbox for executor isolation.",
                author="cell:ws/memory-curator",
                scope=scope,
                tags=("sandbox",),
                status="superseded",
                superseded_by="memory://notes/sandbox-runtime-v2",
                expected_sha256=r_v1.claim_check.sha256,
            )

            # Default search & list exclude superseded
            res_default = svc.search(query="executor isolation", scope=scope)
            self.assertEqual([h.claim_check.uri for h in res_default.hits], [r_v2.claim_check.uri])
            listed_default = svc.list_documents(scope=scope)
            self.assertEqual([m.uri for m in listed_default], [r_v2.claim_check.uri])

            # include_superseded=True surfaces both
            res_all = svc.search(query="executor isolation", scope=scope, include_superseded=True)
            self.assertEqual(
                {h.claim_check.uri for h in res_all.hits},
                {r_v1_sup.claim_check.uri, r_v2.claim_check.uri},
            )
            listed_all = svc.list_documents(scope=scope, include_superseded=True)
            self.assertEqual(len(listed_all), 2)

            # Direct get resolves BOTH active and superseded with intact SHA-256
            got_v1 = svc.get(
                uri=r_v1_sup.claim_check.uri,
                scope=scope,
                expected_sha256=r_v1_sup.claim_check.sha256,
            )
            self.assertEqual(got_v1.meta.status, "superseded")
            self.assertEqual(got_v1.meta.superseded_by, r_v2.claim_check.uri)
            self.assertEqual(got_v1.meta.sha256, r_v1_sup.claim_check.sha256)

            got_v2 = svc.get(
                uri=r_v2.claim_check.uri,
                scope=scope,
                expected_sha256=r_v2.claim_check.sha256,
            )
            self.assertTrue(got_v2.meta.pinned)
            self.assertEqual(got_v2.meta.supersedes, (r_v1_sup.claim_check.uri,))

    def test_md2_capped_index_overflow_check_only_and_acl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc, vault, index_path, _ = self._make_service(tmp)
            full_scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            # Seed 8 active notes and 1 superseded note in notes/, plus 1 active note in secrets/
            for i in range(8):
                svc.put(
                    uri=f"memory://notes/item-{i:02d}",
                    kind="note",
                    title=f"Active Note Number {i:02d}",
                    body=f"Content for active note {i:02d}.",
                    author="human:operator",
                    scope=full_scope,
                    tags=("bench",),
                )
            svc.put(
                uri="memory://notes/item-superseded",
                kind="note",
                title="Old Superseded Note",
                body="Should never appear in INDEX.md.",
                author="human:operator",
                scope=full_scope,
                status="superseded",
                superseded_by="memory://notes/item-00",
            )
            svc.put(
                uri="memory://private/internal-rule",
                kind="note",
                title="Private Namespace Rule",
                body="Protected namespace content.",
                author="human:operator",
                scope=full_scope,
            )

            # Reindex with tight line cap (6 lines: 2 header + 3 entries + 1 overflow marker)
            rep = svc.reindex(scope=full_scope, index_cap_lines=6, index_cap_bytes=8192)
            self.assertFalse(rep.checked_only)
            self.assertEqual(rep.skipped, 0)
            self.assertEqual(rep.indexes_written, ("notes/INDEX.md", "private/INDEX.md"))

            notes_idx = svc.read_index(namespace="notes", scope=AccessScope(read_scopes=("memory://notes/*",)))
            idx_lines = notes_idx.splitlines()
            self.assertLessEqual(len(idx_lines), 6)
            self.assertLessEqual(len(notes_idx.encode("utf-8")), 8192)
            self.assertNotIn("item-superseded", notes_idx)
            self.assertIn("<!-- OVERFLOW: 5 more active notes; use agent-memory search -->", notes_idx)
            # Sorted lexicographically by slug
            self.assertIn("item-00", idx_lines[2])
            self.assertIn("item-01", idx_lines[3])
            self.assertIn("item-02", idx_lines[4])

            # read_scopes ACL blocks forbidden namespace INDEX.md and single-doc scopes
            with self.assertRaises(AccessDeniedError):
                svc.read_index(namespace="private", scope=AccessScope(read_scopes=("memory://notes/*",)))
            with self.assertRaises(AccessDeniedError):
                svc.read_index(
                    namespace="notes",
                    scope=AccessScope(read_scopes=("memory://notes/item-00",)),
                )
            with self.assertRaises(DocumentNotFoundError):
                svc.read_index(namespace="missing", scope=full_scope)

            # Inject a malformed file directly into vault and run reindex(check_only=True)
            bad_file = vault / "notes" / "corrupt-doc.md"
            bad_file.write_text("---\nstatus: bogus_status\n---\nBroken.\n", encoding="utf-8")
            idx_before = (vault / "notes" / "INDEX.md").read_bytes()
            sqlite_mtime_before = index_path.stat().st_mtime_ns

            check_rep = svc.reindex(scope=full_scope, check_only=True)
            self.assertTrue(check_rep.checked_only)
            self.assertEqual(check_rep.skipped, 1)
            self.assertTrue(any("corrupt-doc.md" in w for w in check_rep.warnings))
            self.assertEqual(check_rep.indexes_written, ())
            # Zero mutations to INDEX.md or SQLite
            self.assertEqual((vault / "notes" / "INDEX.md").read_bytes(), idx_before)
            self.assertEqual(index_path.stat().st_mtime_ns, sqlite_mtime_before)

    def test_md3_pre_rrf_relevance_floors_bm25_and_hybrid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. BM25-only mode
            svc_bm25, _, _, _ = self._make_service(str(Path(tmp) / "bm25"), embedder=None)
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            svc_bm25.put(
                uri="memory://notes/podman-proxy",
                kind="note",
                title="Rootless Podman proxy setup",
                body="Podman rootless containers use host proxy IP with internal networking.",
                author="human:operator",
                scope=scope,
            )
            svc_bm25.put(
                uri="memory://notes/sqlite-wal",
                kind="note",
                title="SQLite WAL mode",
                body="SQLite FTS5 BM25 indexing uses WAL mode for concurrent reads.",
                author="human:operator",
                scope=scope,
            )
            svc_bm25.put(
                uri="memory://notes/bus-fencing",
                kind="note",
                title="Agent bus fencing epochs",
                body="Leases enforce monotonic fencing epochs across worktrees.",
                author="human:operator",
                scope=scope,
            )

            # Normal query matches
            ok_bm25 = svc_bm25.search(query="podman rootless", scope=scope, min_bm25=0.1)
            self.assertEqual([h.claim_check.uri for h in ok_bm25.hits], ["memory://notes/podman-proxy"])

            # High floor filters out weak match -> 0 hits
            zero_bm25 = svc_bm25.search(query="podman", scope=scope, min_bm25=999.0)
            self.assertEqual(zero_bm25.hits, ())

            # 2. Hybrid RRF mode (with stub embedder)
            svc_hyb, _, _, _ = self._make_service(str(Path(tmp) / "hyb"), embedder=_StubEmbedder())
            svc_hyb.put(
                uri="memory://notes/podman-proxy",
                kind="note",
                title="Rootless Podman proxy setup",
                body="Podman rootless containers use host proxy IP.",
                author="human:operator",
                scope=scope,
            )
            svc_hyb.put(
                uri="memory://notes/sqlite-wal",
                kind="note",
                title="SQLite WAL mode",
                body="SQLite FTS5 BM25 indexing uses WAL mode.",
                author="human:operator",
                scope=scope,
            )
            svc_hyb.put(
                uri="memory://notes/bus-fencing",
                kind="note",
                title="Agent bus fencing epochs",
                body="Leases enforce monotonic fencing epochs across worktrees.",
                author="human:operator",
                scope=scope,
            )

            # Without pre-RRF cosine floor, unrelated query ("pasta recipe") would get rank-1 RRF 1/61!
            unfiltered = svc_hyb.search(query="pasta recipe", scope=scope)
            self.assertEqual(unfiltered.search_mode, "hybrid_rrf")
            self.assertGreater(len(unfiltered.hits), 0)

            # With pre-RRF min_bm25 + min_cosine floors, unrelated distractor returns 0 hits
            filtered = svc_hyb.search(
                query="pasta recipe",
                scope=scope,
                min_bm25=0.1,
                min_cosine=0.5,
            )
            self.assertEqual(filtered.search_mode, "hybrid_rrf")
            self.assertEqual(filtered.hits, ())

            # Relevant query still passes both floors
            relevant = svc_hyb.search(
                query="podman rootless",
                scope=scope,
                min_bm25=0.1,
                min_cosine=0.5,
            )
            self.assertEqual([h.claim_check.uri for h in relevant.hits], ["memory://notes/podman-proxy"])

    def test_md9_usage_log_projection_and_disposable_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc, vault, index_path, usage_path = self._make_service(tmp)
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            r1 = svc.put(
                uri="memory://notes/telemetry-note",
                kind="note",
                title="Telemetry Note",
                body="Never mutated on read.",
                author="human:operator",
                scope=scope,
            )
            md_path = vault / "notes" / "telemetry-note.md"
            md_bytes_before = md_path.read_bytes()

            # get tracks by default; track=False skips logging
            svc.get(uri=r1.claim_check.uri, scope=scope, actor="cell:ws/dev-exec", trace_id="trc_1")
            svc.get(uri=r1.claim_check.uri, scope=scope, track=False, actor="cell:ws/dev-exec")
            svc.record_usage(
                op="inject",
                uris=[r1.claim_check.uri],
                actor="cell:ws/harness",
                scope=scope,
                trace_id="trc_1",
            )
            svc.record_usage(
                op="inject",
                uris=[r1.claim_check.uri],
                actor="cell:ws/harness",
                scope=scope,
                trace_id="trc_2",
            )
            svc.record_usage(
                op="cite",
                uris=[r1.claim_check.uri],
                actor="cell:ws/dev-exec",
                scope=scope,
                trace_id="trc_1",
            )

            # Vault Markdown untouched & usage.jsonl lives outside vault
            self.assertEqual(md_path.read_bytes(), md_bytes_before)
            self.assertTrue(usage_path.is_file())
            self.assertFalse(usage_path.resolve().is_relative_to(vault.resolve()))

            # Reindex projects usage_stats into disposable SQLite
            rep = svc.reindex(scope=scope)
            self.assertEqual(rep.usage_events_projected, 4)
            rows = svc.stats(scope=scope)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].uri, r1.claim_check.uri)
            self.assertEqual(rows[0].inject_count, 2)
            self.assertEqual(rows[0].fetch_count, 1)
            self.assertEqual(rows[0].cite_count, 1)

            # Delete index.sqlite completely, open fresh index, reindex -> identical stats!
            index_path.unlink()
            fresh_index = SqliteSearchIndex(index_path)
            self.addCleanup(fresh_index.close)
            fresh_svc = MemoryService(
                MarkdownVaultStore(vault),
                fresh_index,
                RegexSanitizer(),
                _FakeClock(),
                usage_log=JsonlUsageLog(usage_path, vault_root=vault),
            )
            fresh_svc.reindex(scope=scope)
            rebuilt_rows = fresh_svc.stats(scope=scope)
            self.assertEqual(rebuilt_rows, rows)


class DreamingV02CliAndMcpE2ETests(unittest.TestCase):
    """CLI and MCP end-to-end verification of v0.2 flags, usage telemetry, and INDEX.md."""

    def _run_cli(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(_BIN_PATH), *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def test_cli_and_mcp_v02_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vault = root / "var" / "vault"
            index = root / "var" / "index.sqlite"
            usage_log = root / "var" / "usage.jsonl"
            common = ["--vault", str(vault), "--index", str(index), "--json"]

            # Put active + superseded notes via CLI v0.2 flags
            p1 = self._run_cli(
                [
                    *common,
                    "put",
                    "--write-scope",
                    "memory://notes/*",
                    "--uri",
                    "memory://notes/rule-v1",
                    "--kind",
                    "note",
                    "--title",
                    "Old Rule v1",
                    "--author",
                    "human:operator",
                    "--status",
                    "superseded",
                    "--superseded-by",
                    "memory://notes/rule-v2",
                    "--body",
                    "Legacy rule body.",
                ]
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            sha_v1 = json.loads(p1.stdout)["claim_check"]["sha256"]

            p2 = self._run_cli(
                [
                    *common,
                    "put",
                    "--write-scope",
                    "memory://notes/*",
                    "--uri",
                    "memory://notes/rule-v2",
                    "--kind",
                    "note",
                    "--title",
                    "Active Rule v2",
                    "--author",
                    "human:operator",
                    "--pinned",
                    "--supersedes",
                    "memory://notes/rule-v1",
                    "--code-ref",
                    "src/agent_memory/cli.py",
                    "--body",
                    "Current active rule body.",
                ]
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)

            # Default usage_log lands at <vault_parent>/usage.jsonl (outside vault)
            p_get_tracked = self._run_cli(
                [
                    *common,
                    "get",
                    "--read-scope",
                    "memory://notes/*",
                    "--actor",
                    "cell:ws/dev-exec",
                    "--trace",
                    "trc_cli",
                    f"memory://notes/rule-v1#sha256={sha_v1}",
                ]
            )
            self.assertEqual(p_get_tracked.returncode, 0, p_get_tracked.stderr)
            self.assertEqual(json.loads(p_get_tracked.stdout)["meta"]["status"], "superseded")
            self.assertTrue(usage_log.is_file())

            # --no-track does not add an event
            lines_before = len(usage_log.read_text(encoding="utf-8").splitlines())
            p_get_notrack = self._run_cli(
                [
                    *common,
                    "get",
                    "--read-scope",
                    "memory://notes/*",
                    "--no-track",
                    "memory://notes/rule-v2",
                ]
            )
            self.assertEqual(p_get_notrack.returncode, 0, p_get_notrack.stderr)
            self.assertEqual(len(usage_log.read_text(encoding="utf-8").splitlines()), lines_before)

            # record-inject and record-cite
            p_inj = self._run_cli(
                [
                    *common,
                    "record-inject",
                    "--read-scope",
                    "memory://notes/*",
                    "--actor",
                    "cell:ws/harness",
                    "--trace",
                    "trc_cli",
                    "--uri",
                    "memory://notes/rule-v2",
                ]
            )
            self.assertEqual(p_inj.returncode, 0, p_inj.stderr)
            self.assertEqual(json.loads(p_inj.stdout)["recorded"], 1)

            p_cite = self._run_cli(
                [
                    *common,
                    "record-cite",
                    "--read-scope",
                    "memory://notes/*",
                    "--actor",
                    "cell:ws/dev-exec",
                    "--uri",
                    "memory://notes/rule-v2",
                ]
            )
            self.assertEqual(p_cite.returncode, 0, p_cite.stderr)

            # Reindex --check passes cleanly (exit 0)
            p_chk = self._run_cli(
                [*common, "reindex", "--check", "--read-scope", "memory://*", "--write-scope", "memory://*"]
            )
            self.assertEqual(p_chk.returncode, 0, p_chk.stderr)
            self.assertTrue(json.loads(p_chk.stdout)["checked_only"])

            # Delete index.sqlite and run full reindex -> builds INDEX.md + projects stats
            index.unlink()
            p_re = self._run_cli(
                [*common, "reindex", "--read-scope", "memory://*", "--write-scope", "memory://*"]
            )
            self.assertEqual(p_re.returncode, 0, p_re.stderr)
            re_data = json.loads(p_re.stdout)
            self.assertEqual(re_data["indexes_written"], ["notes/INDEX.md"])
            self.assertEqual(re_data["usage_events_projected"], 3)

            # index <namespace> works for allowed scope, fails closed for forbidden scope
            p_idx = self._run_cli([*common, "index", "--read-scope", "memory://notes/*", "notes"])
            self.assertEqual(p_idx.returncode, 0, p_idx.stderr)
            self.assertIn("rule-v2", json.loads(p_idx.stdout)["content"])
            self.assertNotIn("rule-v1", json.loads(p_idx.stdout)["content"])

            p_idx_deny = self._run_cli([*common, "index", "--read-scope", "memory://other/*", "notes"])
            self.assertEqual(p_idx_deny.returncode, 2)

            # stats --json returns projected counts
            p_stats = self._run_cli([*common, "stats", "--read-scope", "memory://notes/*"])
            self.assertEqual(p_stats.returncode, 0, p_stats.stderr)
            stats_by_uri = {r["uri"]: r for r in json.loads(p_stats.stdout)["stats"]}
            self.assertEqual(stats_by_uri["memory://notes/rule-v1"]["fetch_count"], 1)
            self.assertEqual(stats_by_uri["memory://notes/rule-v2"]["inject_count"], 1)
            self.assertEqual(stats_by_uri["memory://notes/rule-v2"]["cite_count"], 1)

            # Corrupt file makes reindex --check exit 2
            bad_doc = vault / "notes" / "bad.md"
            bad_doc.write_text("---\nstatus: invalid\n---\nBad.\n", encoding="utf-8")
            p_chk_fail = self._run_cli(
                [*common, "reindex", "--check", "--read-scope", "memory://*", "--write-scope", "memory://*"]
            )
            self.assertEqual(p_chk_fail.returncode, 2)
            bad_doc.unlink()

            # MCP E2E for new v0.2 tools
            mcp_reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "memory_stats", "arguments": {}}},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "memory_read_index", "arguments": {"namespace": "notes"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_record_inject",
                        "arguments": {"uris": ["memory://notes/rule-v2"], "trace_id": "trc_mcp"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_record_cite",
                        "arguments": {"uris": ["memory://notes/rule-v2"], "trace_id": "trc_mcp"},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_search",
                        "arguments": {"query": "rule", "min_bm25": 999.0},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_list",
                        "arguments": {"include_superseded": True},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_get",
                        "arguments": {"uri": "memory://notes/rule-v2", "no_track": True},
                    },
                },
            ]
            proc_mcp = subprocess.run(
                [
                    str(_BIN_PATH),
                    "--vault",
                    str(vault),
                    "--index",
                    str(index),
                    "mcp",
                    "--actor",
                    "cell:ws/mcp-client",
                    "--read-scope",
                    "memory://notes/*",
                    "--write-scope",
                    "memory://notes/*",
                ],
                input="\n".join(json.dumps(r) for r in mcp_reqs) + "\n",
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc_mcp.returncode, 0, proc_mcp.stderr)
            resps = [json.loads(line) for line in proc_mcp.stdout.splitlines() if line.strip()]
            self.assertEqual([r["id"] for r in resps], [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(len(json.loads(resps[0]["result"]["content"][0]["text"])["stats"]), 2)
            self.assertIn("rule-v2", json.loads(resps[1]["result"]["content"][0]["text"])["content"])
            self.assertEqual(json.loads(resps[2]["result"]["content"][0]["text"])["recorded"], 1)
            self.assertEqual(json.loads(resps[3]["result"]["content"][0]["text"])["recorded"], 1)
            self.assertEqual(json.loads(resps[4]["result"]["content"][0]["text"])["hits"], [])
            self.assertEqual(len(json.loads(resps[5]["result"]["content"][0]["text"])["documents"]), 2)
            self.assertEqual(
                json.loads(resps[6]["result"]["content"][0]["text"])["document"]["meta"]["uri"],
                "memory://notes/rule-v2",
            )


if __name__ == "__main__":
    unittest.main()
