"""Tests for C5 (Markdown/YAML/symlinks/torn-write), C6 (Scrub gate & property test), and C7 (Integrity & CAS races)."""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from agent_memory.adapters.frontmatter import (
    parse_markdown_document,
    serialize_markdown_document,
)
from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.sanitizer_regex import RegexSanitizer
from agent_memory.domain import (
    AccessDeniedError,
    AccessScope,
    DocumentMeta,
    DocumentRecord,
    DocumentTooLargeError,
    IntegrityError,
    PreconditionFailedError,
    ScrubResult,
    SecretGateError,
    ValidationError,
    parse_memory_uri,
)
from agent_memory.services import MemoryService


class _FixedClock:
    def __init__(self, dt: datetime) -> None:
        self.dt = dt

    def now(self) -> datetime:
        return self.dt


class _MemoryIndexStub:
    def __init__(self) -> None:
        self.docs: dict[str, DocumentRecord] = {}
        self.embeddings: dict[str, tuple[float, ...]] = {}

    def upsert(self, doc, *, embedding=None, embedding_model=""):
        self.docs[doc.meta.uri] = doc
        if embedding is None:
            self.embeddings.pop(doc.meta.uri, None)
        else:
            self.embeddings[doc.meta.uri] = embedding

    def delete(self, uri: str) -> None:
        self.docs.pop(uri, None)
        self.embeddings.pop(uri, None)

    def replace_all(self, entries) -> None:
        self.docs = {e.doc.meta.uri: e.doc for e in entries}

    def search_bm25(self, **kwargs):
        return []

    def search_vectors(self, **kwargs):
        return []

    def list_documents(self, **kwargs):
        return [d.meta for d in self.docs.values()]

    def coverage(self, *, model: str, dims: int) -> tuple[int, int]:
        return (0, len(self.docs))


def _fake_pem() -> str:
    return (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAtestkeybodyline1\n"
        "-----END " + "RSA PRIVATE KEY-----"
    )


def _fake_truncated_pem() -> str:
    return "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQE"


def _fake_api_key() -> str:
    return "sk-" + "proj-" + ("a1B2c3D4" * 3)


def _fake_gh_token() -> str:
    return "ghp" + "_" + ("AbCdEf1234567890" * 2)


def _fake_aws_key() -> str:
    return "AKIA" + "1234567890ABCDEF"


def _fake_slack_token() -> str:
    return "xoxb" + "-" + "1234567890-abcdef"


class MarkdownAndSymlinkTests(unittest.TestCase):
    """C5: YAML edge cases, unknown-key preservation, symlinks, size cap, torn writes."""

    def test_canonical_write_and_unknown_obsidian_key_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)
            index = _MemoryIndexStub()
            clock = _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc))
            svc = MemoryService(store, index, RegexSanitizer(), clock)
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            # Seed hand-authored Obsidian file with CRLF, BOM, comments, unquoted ISO date, and unknown keys
            uri = parse_memory_uri("memory://notes/obsidian-note")
            target = vault / uri.rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            hand_authored = (
                "\ufeff---\r\n"
                "# Obsidian comment\r\n"
                "uri: memory://notes/obsidian-note\r\n"
                "title: Initial Obsidian Title\r\n"
                "created_at: 2026-12-01T10:00:00Z\r\n"
                "cssclasses:\r\n"
                "  - wide-page\r\n"
                "aliases: [obs-1, obs-2]\r\n"
                "publish: true\r\n"
                "---\r\n\r\n"
                "Old body.\r\n"
            ).encode("utf-8")
            target.write_bytes(hand_authored)

            clock.dt = datetime(2026, 12, 13, 21, 30, 0, tzinfo=timezone.utc)
            res = svc.put(
                uri=uri.raw,
                kind="decision",
                title="Updated Title",
                body="Updated body.\nLine 2.",
                author="cell:workstation/dev-planner",
                scope=scope,
                tags=["zeta", "alpha", "zeta"],
            )
            self.assertFalse(res.created)
            raw = target.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
            self.assertNotIn(b"\r\n", raw)
            text = raw.decode("utf-8")
            self.assertNotIn("sha256:", text)
            # Canonical key order + sorted unknown keys preserved verbatim
            expected_order = [
                "schema_version: 1",
                "uri: memory://notes/obsidian-note",
                "kind: decision",
                'title: "Updated Title"',
                "tags:",
                "  - alpha",
                "  - zeta",
                "author: cell:workstation/dev-planner",
                "created_at: 2026-12-01T10:00:00Z",
                "updated_at: 2026-12-13T21:30:00Z",
                "aliases: [obs-1, obs-2]",
                "cssclasses:\n  - wide-page",
                "publish: true",
            ]
            pos = 0
            for item in expected_order:
                found = text.find(item, pos)
                self.assertNotEqual(found, -1, f"Missing or out-of-order: {item}\n{text}")
                pos = found + len(item)

    def test_yaml_validation_failures_do_not_mutate_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)
            svc = MemoryService(
                store,
                _MemoryIndexStub(),
                RegexSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
            )
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            uri = parse_memory_uri("memory://notes/bad-yaml")
            target = vault / uri.rel_path
            target.parent.mkdir(parents=True, exist_ok=True)

            bad_payloads = [
                b"---\nuri: memory://notes/bad-yaml\nuri: memory://notes/bad-yaml\n---\n\nbody\n",
                b"---\nuri: memory://notes/bad-yaml\ntitle: Unclosed\n",
                b"---\nuri: memory://notes/bad-yaml\nnested:\n  child: 1\n---\n\nbody\n",
                b"---\nuri: memory://notes/bad-yaml\nbody: |\n  multiline\n---\n\nbody\n",
                b"---\nuri: memory://notes/other\n---\n\nbody\n",
            ]
            for payload in bad_payloads:
                target.write_bytes(payload)
                with self.assertRaises(ValidationError):
                    svc.get(uri=uri.raw, scope=scope)
                with self.assertRaises(ValidationError):
                    svc.put(
                        uri=uri.raw,
                        kind="note",
                        title="Overwrite",
                        body="Body",
                        author="human:op",
                        scope=scope,
                    )
                self.assertEqual(target.read_bytes(), payload)

    def test_rejects_external_and_cross_namespace_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            outside = Path(tmp) / "outside.md"
            outside.write_text("# Outside\nsecret\n", encoding="utf-8")

            store = MarkdownVaultStore(vault)
            svc = MemoryService(
                store,
                _MemoryIndexStub(),
                RegexSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
            )
            full_scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            notes_scope = AccessScope(read_scopes=("memory://notes/*",), write_scopes=("memory://notes/*",))

            svc.put(
                uri="memory://sessions/secret",
                kind="session",
                title="Secret session",
                body="Confidential session content",
                author="human:op",
                scope=full_scope,
            )

            # 1. Cross-namespace in-vault symlink: notes/x.md -> ../sessions/secret.md
            notes_link = vault / "notes" / "x.md"
            notes_link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink("../sessions/secret.md", notes_link)
            with self.assertRaises(ValidationError):
                svc.get(uri="memory://notes/x", scope=notes_scope)
            with self.assertRaises(ValidationError):
                svc.put(
                    uri="memory://notes/x",
                    kind="note",
                    title="Attempt",
                    body="Attempt",
                    author="human:op",
                    scope=notes_scope,
                )

            # 2. External symlink
            ext_link = vault / "notes" / "ext.md"
            os.symlink(outside, ext_link)
            with self.assertRaises(ValidationError):
                svc.get(uri="memory://notes/ext", scope=notes_scope)

            # 3. Symlinked directory inside vault
            dir_link = vault / "notes" / "linked"
            os.symlink(vault / "sessions", dir_link)
            with self.assertRaises(ValidationError):
                svc.get(uri="memory://notes/linked/secret", scope=notes_scope)

    def test_oversized_document_and_torn_write_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault, max_document_bytes=512)
            svc = MemoryService(
                store,
                _MemoryIndexStub(),
                RegexSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
                max_document_bytes=512,
            )
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            svc.put(
                uri="memory://notes/safe",
                kind="note",
                title="Safe",
                body="Initial safe content.",
                author="human:op",
                scope=scope,
            )
            target = vault / "notes" / "safe.md"
            before = target.read_bytes()

            with self.assertRaises(DocumentTooLargeError):
                svc.put(
                    uri="memory://notes/safe",
                    kind="note",
                    title="Too big",
                    body="x" * 600,
                    author="human:op",
                    scope=scope,
                )
            self.assertEqual(target.read_bytes(), before)

            # Simulate failure in os.replace: prior file untouched, zero .tmp files left
            with mock.patch("agent_memory.adapters.markdown_store.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(Exception):
                    svc.put(
                        uri="memory://notes/safe",
                        kind="note",
                        title="Should fail",
                        body="Corrupt attempt",
                        author="human:op",
                        scope=scope,
                    )
            self.assertEqual(target.read_bytes(), before)
            leftover_tmps = [p.name for p in target.parent.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftover_tmps, [])


class SecretGateAndPropertyTests(unittest.TestCase):
    """C6: Secret-scrub gate on put, seeded idempotence property test, and reindex secret skipping."""

    def test_scrubs_all_secret_families_before_hash_disk_index_and_embedder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)
            index = _MemoryIndexStub()
            embedded_inputs: list[str] = []

            class _SpyEmbedder:
                model = "local-stub"

                def embed(self, texts):
                    embedded_inputs.extend(texts)
                    return [(1.0, 0.0)]

            svc = MemoryService(
                store,
                index,
                RegexSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
                embedder=_SpyEmbedder(),
            )
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            pem = _fake_pem()
            api = _fake_api_key()
            gh = _fake_gh_token()
            aws = _fake_aws_key()
            slk = _fake_slack_token()
            bearer = "Bearer " + ("AbCdEf0123456789" * 2)
            env_secret = "MY_SERVICE_SECRET=" + ("supersecretvalue123" * 1)

            res = svc.put(
                uri="memory://notes/secrets",
                kind="note",
                title=f"Key {api}",
                body=f"{pem}\n{gh}\n{aws}\n{slk}\n{bearer}\n{env_secret}\n",
                author="human:op",
                scope=scope,
                tags=[f"tok-{aws}"],
            )
            self.assertGreaterEqual(res.redactions_applied, 7)
            raw_on_disk = (vault / "notes" / "secrets.md").read_text(encoding="utf-8")
            for raw_secret in [api, gh, aws, slk, "AbCdEf0123456789", "supersecretvalue123", "MIIEowIBAAKCAQEAtestkeybodyline1"]:
                self.assertNotIn(raw_secret, raw_on_disk)
                self.assertNotIn(raw_secret, embedded_inputs[0])
            self.assertEqual(
                res.claim_check.sha256,
                hashlib.sha256((vault / "notes" / "secrets.md").read_bytes()).hexdigest(),
            )

    def test_seeded_scrub_idempotence_property(self) -> None:
        rng = random.Random(0x5EED)
        sanitizer = RegexSanitizer()
        fragments = [
            _fake_pem(),
            _fake_truncated_pem(),
            _fake_api_key(),
            _fake_gh_token(),
            "github_pat_" + ("A1b2C3d4E5" * 3),
            _fake_aws_key(),
            _fake_slack_token(),
            "Bearer " + ("ZxCvBnM123456789" * 2),
            "Bearer [REDACTED:TOKEN]",
            'DB_PASSWORD="' + ("VerySecretPass99" * 1) + '"',
            "API_KEY=[REDACTED:API_KEY]",
            "FOO_TOKEN=[REDACTED]",
            "normal prose sentence.",
            "https://localhost:8080/embed",
            "\n\n",
            " ",
            "",
        ]
        for _ in range(150):
            chosen = [rng.choice(fragments) for _ in range(rng.randint(1, 8))]
            sample = "".join(chosen)
            first = sanitizer.scrub(sample)
            second = sanitizer.scrub(first.text)
            self.assertEqual(second.text, first.text)
            self.assertEqual(second.redaction_count, 0)
            self.assertFalse(sanitizer.has_secrets(first.text))

    def test_put_fails_closed_on_sanitizer_fault_or_residue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)
            index = _MemoryIndexStub()
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            class _BrokenSanitizer:
                def scrub(self, text: str) -> ScrubResult:
                    raise RuntimeError("boom")

                def has_secrets(self, text: str) -> bool:
                    return False

            svc_broken = MemoryService(
                store,
                index,
                _BrokenSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
            )
            with self.assertRaises(SecretGateError):
                svc_broken.put(
                    uri="memory://notes/fault",
                    kind="note",
                    title="Fault",
                    body="Body",
                    author="human:op",
                    scope=scope,
                )
            self.assertFalse((vault / "notes" / "fault.md").exists())

            class _LeakySanitizer:
                def scrub(self, text: str) -> ScrubResult:
                    return ScrubResult(text=text, redaction_count=0, rules_triggered=())

                def has_secrets(self, text: str) -> bool:
                    return bool(text)

            svc_leaky = MemoryService(
                store,
                index,
                _LeakySanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
            )
            with self.assertRaises(SecretGateError):
                svc_leaky.put(
                    uri="memory://notes/leaky",
                    kind="note",
                    title="Leaky",
                    body="secret residue",
                    author="human:op",
                    scope=scope,
                )
            self.assertFalse((vault / "notes" / "leaky.md").exists())

    def test_reindex_skips_secret_bearing_hand_edited_files_without_mutating_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)
            index = _MemoryIndexStub()
            embedded_inputs: list[str] = []

            class _SpyEmbedder:
                model = "local-stub"

                def embed(self, texts):
                    embedded_inputs.extend(texts)
                    return [(1.0, 0.0) for _ in texts]

            svc = MemoryService(
                store,
                index,
                RegexSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
                embedder=_SpyEmbedder(),
            )
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))

            # Clean doc
            svc.put(
                uri="memory://notes/clean",
                kind="note",
                title="Clean doc",
                body="Safe content",
                author="human:op",
                scope=scope,
            )
            embedded_inputs.clear()

            # Out-of-band file with secret in body
            dirty_body_path = vault / "notes" / "dirty-body.md"
            dirty_body_raw = f"# Dirty Body\nToken: {_fake_gh_token()}\n".encode("utf-8")
            dirty_body_path.write_bytes(dirty_body_raw)

            # Out-of-band file with secret in preserved Obsidian frontmatter property
            dirty_fm_path = vault / "notes" / "dirty-fm.md"
            dirty_fm_raw = (
                "---\n"
                "uri: memory://notes/dirty-fm\n"
                f"custom_token: {_fake_api_key()}\n"
                "---\n\n"
                "Clean body.\n"
            ).encode("utf-8")
            dirty_fm_path.write_bytes(dirty_fm_raw)

            report = svc.reindex(scope=scope)
            self.assertEqual(report.indexed, 1)
            self.assertEqual(report.skipped, 2)
            self.assertIn("memory://notes/clean", index.docs)
            self.assertNotIn("memory://notes/dirty-body", index.docs)
            self.assertNotIn("memory://notes/dirty-fm", index.docs)
            # Disk files untouched
            self.assertEqual(dirty_body_path.read_bytes(), dirty_body_raw)
            self.assertEqual(dirty_fm_path.read_bytes(), dirty_fm_raw)
            # Embedder saw only clean doc
            self.assertEqual(len(embedded_inputs), 1)
            self.assertNotIn("ghp_", embedded_inputs[0])
            self.assertNotIn("sk-", embedded_inputs[0])


class IntegrityAndConcurrencyTests(unittest.TestCase):
    """C7: Claim-Check SHA-256 verification and two-process create-only/CAS races."""

    def test_get_verify_and_delete_cas_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            store = MarkdownVaultStore(vault)
            index = _MemoryIndexStub()
            svc = MemoryService(
                store,
                index,
                RegexSanitizer(),
                _FixedClock(datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)),
            )
            scope = AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",))
            res = svc.put(
                uri="memory://notes/cas",
                kind="note",
                title="CAS",
                body="v1",
                author="human:op",
                scope=scope,
                expected_sha256="",
            )
            v1_sha = res.claim_check.sha256
            self.assertTrue(svc.verify(uri="memory://notes/cas", expected_sha256=v1_sha, scope=scope).ok)

            # Wrong CAS on delete fails closed leaving file intact
            wrong_sha = ("0" if v1_sha[0] != "0" else "1") + v1_sha[1:]
            with self.assertRaises(PreconditionFailedError):
                svc.delete(uri="memory://notes/cas", scope=scope, expected_sha256=wrong_sha)
            self.assertTrue((vault / "notes" / "cas.md").exists())

            # Tamper disk bytes -> get fails with IntegrityError, verify returns ok=False
            target = vault / "notes" / "cas.md"
            target.write_bytes(target.read_bytes() + b"\ntampered\n")
            with self.assertRaises(IntegrityError):
                svc.get(uri="memory://notes/cas", scope=scope, expected_sha256=v1_sha)
            ver = svc.verify(uri="memory://notes/cas", expected_sha256=v1_sha, scope=scope)
            self.assertFalse(ver.ok)

    def test_two_process_concurrent_create_only_and_cas_race(self) -> None:
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        worker_script = (
            "import json, sys, time\n"
            "from datetime import datetime, timezone\n"
            "from pathlib import Path\n"
            "from agent_memory.adapters.markdown_store import MarkdownVaultStore\n"
            "from agent_memory.adapters.sanitizer_regex import RegexSanitizer\n"
            "from agent_memory.adapters.sqlite_index import SqliteSearchIndex\n"
            "from agent_memory.domain import AccessScope, PreconditionFailedError\n"
            "from agent_memory.services import MemoryService\n"
            "class Clk:\n"
            "    def now(self): return datetime(2026, 12, 13, 20, 0, 0, tzinfo=timezone.utc)\n"
            "vault = Path(sys.argv[1])\n"
            "db = Path(sys.argv[2])\n"
            "tag = sys.argv[3]\n"
            "expected = sys.argv[4]\n"
            "go_file = Path(sys.argv[5])\n"
            "while not go_file.exists(): time.sleep(0.002)\n"
            "idx = SqliteSearchIndex(db)\n"
            "svc = MemoryService(MarkdownVaultStore(vault), idx, RegexSanitizer(), Clk())\n"
            "scope = AccessScope(read_scopes=('memory://*',), write_scopes=('memory://*',))\n"
            "try:\n"
            "    r = svc.put(uri='memory://notes/race', kind='note', title=tag, body=tag, author='human:op', scope=scope, expected_sha256=expected)\n"
            "    print(json.dumps({'status': 'ok', 'sha256': r.claim_check.sha256}))\n"
            "except PreconditionFailedError:\n"
            "    print(json.dumps({'status': 'conflict'}))\n"
            "finally:\n"
            "    idx.close()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "vault"
            db = Path(tmp) / "index.sqlite"
            go_a = Path(tmp) / "go_a"
            env = {**os.environ, "PYTHONPATH": src_dir}
            p1 = subprocess.Popen(
                [sys.executable, "-c", worker_script, str(vault), str(db), "p1", "", str(go_a)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", worker_script, str(vault), str(db), "p2", "", str(go_a)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            go_a.write_text("go", encoding="utf-8")
            o1, e1 = p1.communicate(timeout=15)
            o2, e2 = p2.communicate(timeout=15)
            self.assertEqual(p1.returncode, 0, e1)
            self.assertEqual(p2.returncode, 0, e2)
            import json

            r1, r2 = json.loads(o1), json.loads(o2)
            statuses = sorted([r1["status"], r2["status"]])
            self.assertEqual(statuses, ["conflict", "ok"])
            v1_sha = r1["sha256"] if r1["status"] == "ok" else r2["sha256"]

            # Part (b): concurrent CAS update against v1_sha
            go_b = Path(tmp) / "go_b"
            p3 = subprocess.Popen(
                [sys.executable, "-c", worker_script, str(vault), str(db), "p3", v1_sha, str(go_b)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            p4 = subprocess.Popen(
                [sys.executable, "-c", worker_script, str(vault), str(db), "p4", v1_sha, str(go_b)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            go_b.write_text("go", encoding="utf-8")
            o3, e3 = p3.communicate(timeout=15)
            o4, e4 = p4.communicate(timeout=15)
            self.assertEqual(p3.returncode, 0, e3)
            self.assertEqual(p4.returncode, 0, e4)
            r3, r4 = json.loads(o3), json.loads(o4)
            self.assertEqual(sorted([r3["status"], r4["status"]]), ["conflict", "ok"])
            winner_sha = r3["sha256"] if r3["status"] == "ok" else r4["sha256"]
            disk_sha = hashlib.sha256((vault / "notes" / "race.md").read_bytes()).hexdigest()
            self.assertEqual(winner_sha, disk_sha)

            from agent_memory.adapters.sqlite_index import SqliteSearchIndex

            idx = SqliteSearchIndex(db)
            try:
                listed = idx.list_documents(
                    scope=AccessScope(read_scopes=("memory://*",), write_scopes=("memory://*",)),
                    limit=10,
                )
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0].sha256, disk_sha)
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()
