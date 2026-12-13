"""Tests for C1 (URI/Actor/SHA-256), C2 (Scope ACL), and C4 (RRF & vector math)."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import agent_memory.domain as domain
from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.sanitizer_regex import RegexSanitizer
from agent_memory.domain import (
    MAX_URI_LENGTH,
    AccessDeniedError,
    AccessScope,
    AgentMemoryError,
    ClaimCheckRef,
    ValidationError,
    cosine_dot,
    format_utc_iso,
    normalize_vector,
    parse_actor_id,
    parse_memory_uri,
    rrf_fuse,
    split_claim_check_arg,
    validate_kind,
    validate_namespace,
    validate_scope_pattern,
    validate_sha256,
)
from agent_memory.services import MemoryService


class DomainValidationTests(unittest.TestCase):
    """C1: URI, Actor, SHA-256, error hierarchy, and no domain.utc_now()."""

    def test_error_hierarchy_does_not_shadow_builtin_memory_error(self) -> None:
        self.assertIsNot(AgentMemoryError, MemoryError)
        self.assertFalse(issubclass(AgentMemoryError, MemoryError))
        self.assertTrue(issubclass(ValidationError, AgentMemoryError))
        self.assertFalse(hasattr(domain, "utc_now"))

    def test_canonical_uri_and_claim_check_fragment(self) -> None:
        parsed = parse_memory_uri("memory://notes/2026/spec-123.v1_alpha")
        self.assertEqual(parsed.namespace, "notes")
        self.assertEqual(parsed.rel_path, "notes/2026/spec-123.v1_alpha.md")

        digest = "A" * 64
        ref = ClaimCheckRef(uri=parsed.raw, sha256=validate_sha256(digest))
        self.assertEqual(ref.sha256, "a" * 64)
        uri_only, sha = split_claim_check_arg(ref.as_fragment())
        self.assertEqual(uri_only, parsed.raw)
        self.assertEqual(sha, "a" * 64)
        self.assertEqual(split_claim_check_arg(parsed.raw), (parsed.raw, None))

    def test_rejects_malformed_uris(self) -> None:
        bad_uris = [
            "",
            "http://notes/spec-123",
            "memory://notes",
            "memory:///spec-123",
            "memory://notes/",
            "memory://notes/spec-123.md",
            "memory://notes/spec-123.MD",
            "memory://notes/../sessions/secret",
            "memory://notes/./a",
            "memory://notes\\a",
            "memory://notes/with space",
            "memory://notes/a\x00b",
            "memory://notes/100%25",
            "memory://Notes/a",
            "memory://notes/a#frag",
            "memory://notes/a?q=1",
            "memory://notes/" + ("a" * 65),
            "memory://notes/" + "/".join(["seg"] * 65),
        ]
        for bad in bad_uris:
            with self.subTest(uri=bad):
                with self.assertRaises(ValidationError):
                    parse_memory_uri(bad)
        self.assertEqual(MAX_URI_LENGTH, 256)

    def test_actor_id_grammar(self) -> None:
        self.assertEqual(parse_actor_id("cell:workstation/dev-planner"), "cell:workstation/dev-planner")
        self.assertEqual(parse_actor_id("human:operator_1"), "human:operator_1")
        self.assertEqual(parse_actor_id("system:reindexer"), "system:reindexer")

        for bad in [
            "",
            "cell:workstation",
            "cell:workstation/a/b",
            "cell:Workstation/a",
            "human:",
            "role:planner",
            "unknown:x",
        ]:
            with self.subTest(actor=bad):
                with self.assertRaises(ValidationError):
                    parse_actor_id(bad)

    def test_sha256_and_kind_and_format_utc_iso(self) -> None:
        for bad_sha in ["", "a" * 63, "a" * 65, "z" * 64]:
            with self.assertRaises(ValidationError):
                validate_sha256(bad_sha)
        with self.assertRaises(ValidationError):
            split_claim_check_arg("memory://notes/a#md5=" + ("a" * 32))
        with self.assertRaises(ValidationError):
            validate_kind("reminder")
        validate_namespace("notes")
        with self.assertRaises(ValidationError):
            validate_namespace("notes.md")
        dt = datetime(2026, 12, 13, 20, 0, 0, 123456, tzinfo=timezone.utc)
        self.assertEqual(format_utc_iso(dt), "2026-12-13T20:00:00Z")


class ScopeAclTests(unittest.TestCase):
    """C2: Scope pattern grammar, wildcard/underscore isolation, and can_reindex()."""

    def test_scope_matching_and_prefix_isolation(self) -> None:
        scope = AccessScope(
            read_scopes=("memory://notes/*", "memory://decisions/adr-001"),
            write_scopes=("memory://my_notes/*",),
        )
        self.assertTrue(scope.can_read("memory://notes/spec-123"))
        self.assertTrue(scope.can_read("memory://notes/nested/item"))
        self.assertTrue(scope.can_read("memory://decisions/adr-001"))
        self.assertFalse(scope.can_read("memory://notes-private/a"))
        self.assertFalse(scope.can_read("memory://decisions/adr-002"))
        self.assertFalse(scope.can_read("memory://sessions/s1"))

        # Underscore must never act as SQL single-char wildcard
        self.assertTrue(scope.can_write("memory://my_notes/a"))
        self.assertFalse(scope.can_write("memory://myxnotes/a"))

    def test_full_vault_and_can_reindex(self) -> None:
        read_only_all = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://notes/*",))
        self.assertFalse(read_only_all.can_reindex())
        write_only_all = AccessScope(read_scopes=("memory://notes/*",), write_scopes=("memory://*",))
        self.assertFalse(write_only_all.can_reindex())
        both_all = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
        self.assertTrue(both_all.can_reindex())
        self.assertTrue(both_all.can_read("memory://anything/doc"))

    def test_rejects_invalid_scope_patterns_and_wildcards_in_can_read(self) -> None:
        for bad in [
            "",
            "notes/*",
            "memory://notes*",
            "memory://*/secret",
            "memory://notes/*/item",
            "memory://my%notes/*",
            "memory://notes/../x/*",
            "memory://notes/a.md/*",
        ]:
            with self.subTest(pattern=bad):
                with self.assertRaises(ValidationError):
                    validate_scope_pattern(bad)

        scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
        with self.assertRaises(ValidationError):
            scope.can_read("memory://*")
        with self.assertRaises(ValidationError):
            scope.can_write("memory://notes/*")
        with self.assertRaises(ValidationError):
            AccessScope(read_scopes="memory://*")  # type: ignore[arg-type]


class RrfAndVectorMathTests(unittest.TestCase):
    """C4: Pure RRF fusion and unit vector normalization."""

    def test_rrf_boosts_overlap_and_tiebreaks_by_uri(self) -> None:
        fused = rrf_fuse(
            bm25_uris=["memory://notes/b", "memory://notes/a", "memory://notes/c"],
            vector_uris=["memory://notes/c", "memory://notes/a", "memory://notes/d"],
            k=60,
            limit=10,
        )
        # a: 1/62 + 1/62 = 2/62
        # c: 1/63 + 1/61 -> slightly smaller than 2/62 (62^2=3844 vs 61*63=3843 -> 124/3844 vs 124/3843 -> c > a!)
        # Verify exact scores and tie breaking on equal scores
        by_uri = {uri: (score, rb, rv) for uri, score, rb, rv in fused}
        self.assertAlmostEqual(by_uri["memory://notes/c"][0], 1.0 / 63 + 1.0 / 61)
        self.assertAlmostEqual(by_uri["memory://notes/a"][0], 1.0 / 62 + 1.0 / 62)
        self.assertGreater(by_uri["memory://notes/c"][0], by_uri["memory://notes/b"][0])
        # b (rank 1 in bm25 only) and d (rank 3 in vector only) have distinct scores; test exact tie:
        tied = rrf_fuse(
            bm25_uris=["memory://notes/z", "memory://notes/a"],
            vector_uris=["memory://notes/a", "memory://notes/z"],
            k=60,
            limit=10,
        )
        self.assertEqual([item[0] for item in tied], ["memory://notes/a", "memory://notes/z"])

    def test_normalize_vector_and_cosine_dot(self) -> None:
        unit = normalize_vector([3.0, 4.0])
        self.assertAlmostEqual(unit[0], 0.6)
        self.assertAlmostEqual(unit[1], 0.8)
        self.assertAlmostEqual(cosine_dot(unit, unit), 1.0)

        for bad in [[], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0], [True, False]]:
            with self.assertRaises(ValidationError):
                normalize_vector(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValidationError):
            cosine_dot([1.0, 0.0], [1.0])


class NoExistenceOracleTests(unittest.TestCase):
    """C3 (service layer): unauthorized get/verify/delete reveal zero existence signal."""

    def test_unauthorized_operations_fail_identically_for_existing_and_missing_uris(self) -> None:
        class _Clock:
            def now(self) -> datetime:
                return datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)

        class _NoopIndex:
            def upsert(self, *a, **kw): pass
            def delete(self, *a, **kw): pass
            def replace_all(self, *a, **kw): pass
            def search_bm25(self, **kw): return []
            def search_vectors(self, **kw): return []
            def list_documents(self, **kw): return []
            def coverage(self, **kw): return (0, 0)

        with tempfile.TemporaryDirectory() as tmp:
            svc = MemoryService(
                MarkdownVaultStore(Path(tmp) / "vault"),
                _NoopIndex(),
                RegexSanitizer(),
                _Clock(),
            )
            admin = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            res = svc.put(
                uri="memory://sessions/secret-doc",
                kind="session",
                title="Secret",
                body="Private body",
                author="human:op",
                scope=admin,
            )
            notes_only = AccessScope(
                read_scopes=("memory://notes/*",),
                write_scopes=("memory://notes/*",),
            )
            empty_scope = AccessScope()

            for target in ("memory://sessions/secret-doc", "memory://sessions/nonexistent"):
                with self.assertRaises(AccessDeniedError) as cm_get:
                    svc.get(uri=target, scope=notes_only)
                with self.assertRaises(AccessDeniedError) as cm_ver:
                    svc.verify(uri=target, expected_sha256=res.claim_check.sha256, scope=notes_only)
                with self.assertRaises(AccessDeniedError) as cm_del:
                    svc.delete(uri=target, scope=notes_only)
                self.assertIn(target, str(cm_get.exception))
                self.assertIn(target, str(cm_ver.exception))
                self.assertIn(target, str(cm_del.exception))

            with self.assertRaises(AccessDeniedError):
                svc.search(query="Private", scope=empty_scope)
            with self.assertRaises(AccessDeniedError):
                svc.list_documents(scope=empty_scope)
            with self.assertRaises(AccessDeniedError):
                svc.reindex(scope=notes_only)


if __name__ == "__main__":
    unittest.main()
