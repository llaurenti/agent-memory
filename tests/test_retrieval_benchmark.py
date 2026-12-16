"""Layer 2 0-LLM Golden Retrieval Benchmark (MD-11 / MD-I7).

Runs deterministically inside check_invariants.py with 0 LLM calls, 0 network, and 0 skips.
"""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.sanitizer_regex import RegexSanitizer
from agent_memory.adapters.sqlite_index import SqliteSearchIndex
from agent_memory.domain import AccessScope
from agent_memory.services import MemoryService


class _FixedClock:
    def __init__(self) -> None:
        self._now = datetime(2026, 12, 15, 9, 0, 0, tzinfo=timezone.utc)

    def now(self) -> datetime:
        val = self._now
        self._now = self._now + timedelta(seconds=1)
        return val


class _DeterministicTopicEmbedder:
    """Zero-network deterministic topic embedder for hybrid RRF distractor testing."""

    model = "golden-topic-v1"
    _TOPICS: tuple[tuple[str, ...], ...] = (
        ("sandbox", "worktree", "read_file", "agy"),
        ("verifier", "queue", "collision", "decide"),
        ("ratchet", "invariants", "pyproject", "lines"),
        ("sanitization", "redaction", "sanitizer", "scrub"),
        ("podman", "internal", "proxy", "rootless", "docker_sandbox"),
    )

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            low = text.lower()
            vec = [float(sum(1 for kw in kws if kw in low)) for kws in self._TOPICS]
            if all(v == 0.0 for v in vec):
                # Orthogonal distractor axis so unrelated queries have cosine 0.0 with all notes
                vec.append(1.0)
            else:
                vec.append(0.0)
            vectors.append(tuple(vec))
        return vectors


# Frozen Harness Mesh sharp-edge consolidated notes (concise, high-signal)
_CONSOLIDATED_NOTES: tuple[dict[str, object], ...] = (
    {
        "uri": "memory://notes/sandbox-worktree-read-rule",
        "title": "Sandbox executors must read files inside cwd worktree",
        "tags": ("sandbox", "worktree"),
        "code_refs": ("scripts/mesh_runner.py",),
        "body": (
            "In agy --sandbox mode, calling read_file on any path outside the cwd git worktree "
            "aborts the turn immediately. Always read ./SPEC.md and ./CONSTITUTION.md locally."
        ),
    },
    {
        "uri": "memory://notes/verifier-queue-collision",
        "title": "Avoid human decide and dev-verifier queue collision",
        "tags": ("verifier", "bus"),
        "code_refs": ("scripts/dev_verifier.py",),
        "body": (
            "When running human decide concurrently with dev-verifier polling, ensure envelopes "
            "carry distinct target roles so dev-verifier does not race human approval queues."
        ),
    },
    {
        "uri": "memory://notes/line-ratchet-preservation",
        "title": "Preserve line_ratchet and [tool.invariants] governance caps",
        "tags": ("invariants", "ratchet"),
        "code_refs": ("pyproject.toml", "scripts/check_invariants.py"),
        "body": (
            "Autonomous cells must never raise line_ratchet caps or edit [tool.invariants] in "
            "pyproject.toml. Split modules under src/ into packages to stay under 500 lines."
        ),
    },
    {
        "uri": "memory://notes/sanitization-test-fixtures",
        "title": "Secret handling in test_sanitization.py without raw literals",
        "tags": ("sanitization", "security"),
        "code_refs": ("src/agent_memory/adapters/sanitizer_regex.py",),
        "body": (
            "Build synthetic test_sanitization.py tokens dynamically via string concatenation "
            "so check_invariants.py secret scanning never flags tracked test files."
        ),
    },
    {
        "uri": "memory://notes/podman-internal-proxy-v2",
        "title": "Rootless Podman --internal network with explicit proxy IP",
        "tags": ("podman", "sandbox"),
        "supersedes": ("memory://notes/podman-internal-proxy-v1",),
        "code_refs": ("scripts/mesh_runner.py",),
        "body": (
            "Use rootless Podman with --internal networking and bind the host proxy IP explicitly. "
            "Replaces legacy docker_sandbox container bridge configuration."
        ),
    },
)

# Superseded v1 note (must be excluded from default search, resolvable by direct get)
_SUPERSEDED_V1_NOTE: dict[str, object] = {
    "uri": "memory://notes/podman-internal-proxy-v1",
    "title": "Legacy docker_sandbox bridge networking setup",
    "tags": ("podman", "sandbox"),
    "status": "superseded",
    "superseded_by": "memory://notes/podman-internal-proxy-v2",
    "body": (
        "Legacy convention: use docker_sandbox bridge networking with default host gateway "
        "for container proxy IP routing."
    ),
}


def _verbose_raw_handoff(topic_title: str, incident_summary: str) -> str:
    """Build a realistic verbose raw session handoff (~1.2 KB) for byte-efficiency comparison."""
    transcript_noise = (
        "## Turn Log & Diagnostics\n"
        "- Inspected working directory, ran unit test suite, reviewed trace logs and stderr.\n"
        "- Verified git branch state, lease fencing epoch, and envelope TTL hops.\n"
        "- Checked intermediate scratch outputs and retried after adjusting invocation flags.\n"
        "- Confirmed no governance files were modified during investigation.\n"
    ) * 4
    return (
        f"# Raw Session Handoff: {topic_title}\n\n"
        f"## Incident Summary\n{incident_summary}\n\n"
        f"{transcript_noise}\n"
        "## Next Steps\nFollow up in the next slice and consolidate into a durable note.\n"
    )


class GoldenRetrievalBenchmarkTests(unittest.TestCase):
    """MD-11: Deterministic Layer 2 IR benchmark over frozen Harness Mesh sharp edges."""

    def _seed_fixture_vault(
        self,
        tmp: str,
        *,
        embedder: _DeterministicTopicEmbedder | None = None,
    ) -> tuple[MemoryService, str, dict[str, int]]:
        root = Path(tmp)
        store = MarkdownVaultStore(root / "vault")
        index = SqliteSearchIndex(root / "index.sqlite")
        self.addCleanup(index.close)
        svc = MemoryService(store, index, RegexSanitizer(), _FixedClock(), embedder=embedder)
        scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

        # Seed superseded v1 first
        r_v1 = svc.put(
            uri=str(_SUPERSEDED_V1_NOTE["uri"]),
            kind="decision",
            title=str(_SUPERSEDED_V1_NOTE["title"]),
            body=str(_SUPERSEDED_V1_NOTE["body"]),
            author="cell:ws/memory-curator",
            scope=scope,
            tags=tuple(_SUPERSEDED_V1_NOTE["tags"]),  # type: ignore[arg-type]
            status="superseded",
            superseded_by=str(_SUPERSEDED_V1_NOTE["superseded_by"]),
        )

        raw_bytes_by_note: dict[str, int] = {}
        for idx, spec in enumerate(_CONSOLIDATED_NOTES, start=1):
            uri = str(spec["uri"])
            svc.put(
                uri=uri,
                kind="note",
                title=str(spec["title"]),
                body=str(spec["body"]),
                author="cell:ws/memory-curator",
                scope=scope,
                tags=tuple(spec["tags"]),  # type: ignore[arg-type]
                supersedes=tuple(spec.get("supersedes", ())),  # type: ignore[arg-type]
                code_refs=tuple(spec.get("code_refs", ())),  # type: ignore[arg-type]
            )
            raw_body = _verbose_raw_handoff(str(spec["title"]), str(spec["body"]))
            r_raw = svc.put(
                uri=f"memory://sessions/raw-handoff-{idx:02d}",
                kind="session",
                title=f"Raw Handoff {idx:02d}: {spec['title']}",
                body=raw_body,
                author="cell:ws/dev-executor",
                scope=scope,
                tags=tuple(spec["tags"]),  # type: ignore[arg-type]
            )
            raw_bytes_by_note[uri] = r_raw.meta.size_bytes

        return svc, r_v1.claim_check.sha256, raw_bytes_by_note

    def test_md11_recall_at_3_byte_efficiency_zero_contradiction_and_distractor_precision(self) -> None:
        queries: tuple[tuple[str, str], ...] = (
            ("agy sandbox read_file outside worktree", "memory://notes/sandbox-worktree-read-rule"),
            ("human decide dev-verifier queue collision", "memory://notes/verifier-queue-collision"),
            ("line_ratchet pyproject.toml tool.invariants", "memory://notes/line-ratchet-preservation"),
            ("test_sanitization.py secret scanning literals", "memory://notes/sanitization-test-fixtures"),
            ("rootless podman internal proxy IP docker_sandbox", "memory://notes/podman-internal-proxy-v2"),
        )
        distractors: tuple[str, ...] = (
            "sourdough bread fermentation hydration schedule",
            "alpine ski waxing temperature chart",
            "classical baroque harpsichord tuning temperament",
        )

        with tempfile.TemporaryDirectory() as tmp:
            svc, v1_sha, raw_bytes_by_note = self._seed_fixture_vault(
                tmp, embedder=_DeterministicTopicEmbedder()
            )
            notes_scope = AccessScope(read_scopes=("memory://notes/*",))
            all_scope = AccessScope(read_scopes=("memory://*",))

            # 1. Recall@3 == 1.0 & strictly fewer injected bytes than raw session handoffs
            hits_in_top3 = 0
            total_note_bytes = 0
            total_raw_bytes = 0
            for query, expected_uri in queries:
                resp = svc.search(
                    query=query,
                    scope=notes_scope,
                    limit=3,
                    min_bm25=0.1,
                    min_cosine=0.3,
                )
                top3_uris = [h.claim_check.uri for h in resp.hits]
                if expected_uri in top3_uris:
                    hits_in_top3 += 1
                doc = svc.get(uri=expected_uri, scope=notes_scope, track=False)
                total_note_bytes += doc.meta.size_bytes
                total_raw_bytes += raw_bytes_by_note[expected_uri]

            recall_at_3 = hits_in_top3 / len(queries)
            self.assertEqual(recall_at_3, 1.0)
            self.assertLess(total_note_bytes, total_raw_bytes)

            # 2. Zero v1+v2 contradictions on default search; direct get resolves v1 with intact SHA-256
            regime_resp = svc.search(
                query="docker_sandbox podman proxy IP networking",
                scope=all_scope,
                namespace="notes",
                limit=10,
            )
            returned_uris = [h.claim_check.uri for h in regime_resp.hits]
            self.assertIn("memory://notes/podman-internal-proxy-v2", returned_uris)
            self.assertNotIn("memory://notes/podman-internal-proxy-v1", returned_uris)

            v1_doc = svc.get(
                uri="memory://notes/podman-internal-proxy-v1",
                scope=all_scope,
                expected_sha256=v1_sha,
                track=False,
            )
            self.assertEqual(v1_doc.meta.status, "superseded")
            self.assertEqual(v1_doc.meta.sha256, v1_sha)

            # 3. Zero false positives on unrelated distractor queries above pre-RRF floors
            for bad_query in distractors:
                dist_resp = svc.search(
                    query=bad_query,
                    scope=all_scope,
                    limit=5,
                    min_bm25=0.1,
                    min_cosine=0.3,
                )
                self.assertEqual(
                    dist_resp.hits,
                    (),
                    f"Expected 0 hits for distractor query {bad_query!r}, got {dist_resp.hits}",
                )


if __name__ == "__main__":
    unittest.main()
