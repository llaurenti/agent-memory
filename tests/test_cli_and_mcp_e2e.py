"""Tests for C11 (Data Plane / Art. V surface), C12 (CLI E2E), C13 (MCP E2E), and C14 (Docs)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from agent_memory.adapters.frontmatter import parse_markdown_document
from agent_memory.adapters.mcp_tools import MCP_TOOLS
from agent_memory.cli import build_parser
from agent_memory.domain import parse_memory_uri

_PILLAR_ROOT = Path(__file__).resolve().parents[1]
_BIN_PATH = _PILLAR_ROOT / "bin" / "agent-memory"


def _frame_content_length(payload: dict) -> bytes:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw


def _read_content_length_stream(data: bytes) -> list[dict]:
    msgs: list[dict] = []
    pos = 0
    while pos < len(data):
        header_end = data.find(b"\r\n\r\n", pos)
        if header_end == -1:
            break
        headers = data[pos:header_end].decode("ascii")
        length = 0
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        body_start = header_end + 4
        body = data[body_start : body_start + length]
        msgs.append(json.loads(body.decode("utf-8")))
        pos = body_start + length
    return msgs


class SurfaceBoundaryTests(unittest.TestCase):
    """C11: Pure Data Plane and Art. V CLI/MCP surface checks."""

    def test_cli_and_mcp_expose_zero_scheduler_or_cut_surface(self) -> None:
        parser = build_parser()
        sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
        self.assertEqual(len(sub_actions), 1)
        commands = set(sub_actions[0].choices.keys())
        self.assertEqual(
            commands,
            {
                "put",
                "get",
                "verify",
                "search",
                "list",
                "index",
                "delete",
                "reindex",
                "record-inject",
                "record-cite",
                "stats",
                "mcp",
            },
        )
        forbidden_cmds = {"remind", "due", "notify", "schedule"}
        self.assertTrue(commands.isdisjoint(forbidden_cmds))

        all_opts: set[str] = set()
        for opt_str in parser._option_string_actions:
            all_opts.add(opt_str)
        for sub_parser in sub_actions[0].choices.values():
            all_opts.update(sub_parser._option_string_actions.keys())

        forbidden_flags = {
            "--policy",
            "--role",
            "--operator",
            "--now",
            "--allow-remote-embed",
            "--embed-timeout",
        }
        self.assertTrue(all_opts.isdisjoint(forbidden_flags))

        mcp_names = {t["name"] for t in MCP_TOOLS}
        self.assertEqual(
            mcp_names,
            {
                "memory_put",
                "memory_get",
                "memory_verify",
                "memory_search",
                "memory_list",
                "memory_delete",
                "memory_stats",
                "memory_record_inject",
                "memory_record_cite",
                "memory_read_index",
            },
        )


class CliE2ETests(unittest.TestCase):
    """C12: bin/agent-memory subprocess E2E and exit-code alignment."""

    def _run_cli(self, args: list[str], *, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(_BIN_PATH), *args],
            input=input_text,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def test_full_cli_lifecycle_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = str(Path(tmp) / "vault")
            index = str(Path(tmp) / "index.sqlite")
            common = ["--vault", vault, "--index", index, "--json"]

            # Put via stdin (--body -)
            p_put = self._run_cli(
                [
                    *common,
                    "put",
                    "--write-scope",
                    "memory://notes/*",
                    "--uri",
                    "memory://notes/cli-e2e",
                    "--kind",
                    "note",
                    "--title",
                    "CLI E2E Note",
                    "--author",
                    "human:operator",
                    "--tag",
                    "cli",
                    "--body",
                    "-",
                ],
                input_text="Exponential backoff keeps retries bounded.",
            )
            self.assertEqual(p_put.returncode, 0, p_put.stderr)
            put_data = json.loads(p_put.stdout)
            frag = put_data["claim_check"]["claim_check"]
            sha = put_data["claim_check"]["sha256"]
            self.assertEqual(frag, f"memory://notes/cli-e2e#sha256={sha}")

            # Get using URI#sha256=HEX Claim-Check fragment
            p_get = self._run_cli(
                [*common, "get", "--read-scope", "memory://notes/*", frag]
            )
            self.assertEqual(p_get.returncode, 0, p_get.stderr)
            get_data = json.loads(p_get.stdout)
            self.assertEqual(get_data["meta"]["sha256"], sha)
            self.assertIn("Exponential backoff", get_data["body"])

            # Verify match (exit 0) and mismatch (exit 2)
            p_ver_ok = self._run_cli(
                [*common, "verify", "--read-scope", "memory://notes/*", frag]
            )
            self.assertEqual(p_ver_ok.returncode, 0, p_ver_ok.stderr)
            self.assertTrue(json.loads(p_ver_ok.stdout)["ok"])

            bad_sha = ("0" if sha[0] != "0" else "1") + sha[1:]
            p_ver_bad = self._run_cli(
                [*common, "verify", "--read-scope", "memory://notes/*", "memory://notes/cli-e2e", "--sha256", bad_sha]
            )
            self.assertEqual(p_ver_bad.returncode, 2)
            self.assertFalse(json.loads(p_ver_bad.stdout)["ok"])

            # Search and list
            p_search = self._run_cli(
                [*common, "search", "--read-scope", "memory://notes/*", "backoff"]
            )
            self.assertEqual(p_search.returncode, 0, p_search.stderr)
            s_data = json.loads(p_search.stdout)
            self.assertEqual(len(s_data["hits"]), 1)
            self.assertEqual(s_data["hits"][0]["claim_check"]["sha256"], sha)

            p_list = self._run_cli(
                [*common, "list", "--read-scope", "memory://notes/*"]
            )
            self.assertEqual(p_list.returncode, 0, p_list.stderr)
            self.assertEqual(len(json.loads(p_list.stdout)["documents"]), 1)

            # ACL denial emits exit 2 + structured JSON error on stderr
            p_denied = self._run_cli(
                [*common, "get", "--read-scope", "memory://sessions/*", "memory://notes/cli-e2e"]
            )
            self.assertEqual(p_denied.returncode, 2)
            self.assertEqual(json.loads(p_denied.stderr)["error"], "AccessDeniedError")

            # Reindex requires memory://* in both scopes
            p_reindex = self._run_cli(
                [*common, "reindex", "--read-scope", "memory://*", "--write-scope", "memory://*"]
            )
            self.assertEqual(p_reindex.returncode, 0, p_reindex.stderr)
            self.assertEqual(json.loads(p_reindex.stdout)["indexed"], 1)

            # Delete with CAS --if-match
            p_del = self._run_cli(
                [*common, "delete", "--write-scope", "memory://notes/*", "memory://notes/cli-e2e", "--if-match", sha]
            )
            self.assertEqual(p_del.returncode, 0, p_del.stderr)
            self.assertTrue(json.loads(p_del.stdout)["deleted"])


class McpStdioE2ETests(unittest.TestCase):
    """C13: Stdio MCP startup fail-closed, dual framing, pinned actor/scopes."""

    def test_mcp_fails_closed_when_missing_actor_or_scopes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = str(Path(tmp) / "vault")
            index = str(Path(tmp) / "index.sqlite")
            bad_invocations = [
                ["--vault", vault, "--index", index, "mcp", "--read-scope", "memory://notes/*"],
                ["--vault", vault, "--index", index, "mcp", "--actor", "cell:ws/a"],
                ["--vault", vault, "--index", index, "mcp", "--actor", "badactor", "--read-scope", "memory://notes/*"],
            ]
            for args in bad_invocations:
                proc = subprocess.run(
                    [str(_BIN_PATH), *args],
                    input="",
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, f"Expected exit 2 for {args}, got {proc.returncode}")

    def test_mcp_newline_and_content_length_framing_and_pinned_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault = str(Path(tmp) / "vault")
            index = str(Path(tmp) / "index.sqlite")
            cmd = [
                str(_BIN_PATH),
                "--vault",
                vault,
                "--index",
                index,
                "mcp",
                "--actor",
                "cell:workstation/dev-planner",
                "--read-scope",
                "memory://notes/*",
                "--write-scope",
                "memory://notes/*",
            ]

            # 1. Newline-delimited JSON-RPC session
            nl_requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "ping"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_put",
                        "arguments": {
                            "uri": "memory://notes/mcp-doc",
                            "kind": "note",
                            "title": "MCP Doc",
                            "body": "Pinned actor body.",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_put",
                        "arguments": {
                            "uri": "memory://notes/spoof",
                            "kind": "note",
                            "title": "Spoof",
                            "body": "Body",
                            "author": "human:admin",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_get",
                        "arguments": {"uri": "memory://sessions/secret"},
                    },
                },
            ]
            nl_stdin = "\n".join(json.dumps(r) for r in nl_requests) + "\n"
            proc_nl = subprocess.run(
                cmd,
                input=nl_stdin,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc_nl.returncode, 0, proc_nl.stderr)
            lines = [json.loads(line) for line in proc_nl.stdout.splitlines() if line.strip()]
            # notification produces no response -> 6 responses (ids 1..6)
            self.assertEqual([r["id"] for r in lines], [1, 2, 3, 4, 5, 6])
            self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "agent-memory")
            self.assertEqual(len(lines[2]["result"]["tools"]), 10)

            put_payload = json.loads(lines[3]["result"]["content"][0]["text"])
            self.assertFalse(lines[3]["result"]["isError"])
            self.assertEqual(put_payload["meta"]["author"], "cell:workstation/dev-planner")
            doc_sha = put_payload["claim_check"]["sha256"]

            # Spoofed author fails closed with isError=true ValidationError
            self.assertTrue(lines[4]["result"]["isError"])
            self.assertEqual(json.loads(lines[4]["result"]["content"][0]["text"])["error"], "ValidationError")

            # Out-of-scope fails closed with isError=true AccessDeniedError
            self.assertTrue(lines[5]["result"]["isError"])
            self.assertEqual(json.loads(lines[5]["result"]["content"][0]["text"])["error"], "AccessDeniedError")

            # 2. Content-Length framed JSON-RPC session
            cl_requests = [
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_verify",
                        "arguments": {"uri": "memory://notes/mcp-doc", "expected_sha256": doc_sha},
                    },
                },
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "memory_search", "arguments": {"query": "Pinned"}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "tools/call",
                    "params": {"name": "memory_list", "arguments": {}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "tools/call",
                    "params": {
                        "name": "memory_delete",
                        "arguments": {"uri": "memory://notes/mcp-doc", "expected_sha256": doc_sha},
                    },
                },
            ]
            cl_stdin = b"".join(_frame_content_length(r) for r in cl_requests)
            proc_cl = subprocess.run(
                cmd,
                input=cl_stdin,
                capture_output=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc_cl.returncode, 0, proc_cl.stderr.decode("utf-8", errors="replace"))
            self.assertTrue(proc_cl.stdout.startswith(b"Content-Length:"))
            cl_resps = _read_content_length_stream(proc_cl.stdout)
            self.assertEqual([r["id"] for r in cl_resps], [10, 11, 12, 13])
            self.assertTrue(json.loads(cl_resps[0]["result"]["content"][0]["text"])["ok"])
            self.assertEqual(len(json.loads(cl_resps[1]["result"]["content"][0]["text"])["hits"]), 1)
            self.assertEqual(len(json.loads(cl_resps[2]["result"]["content"][0]["text"])["documents"]), 1)
            self.assertTrue(json.loads(cl_resps[3]["result"]["content"][0]["text"])["deleted"])


class DocSnippetVerificationTests(unittest.TestCase):
    """C14: Constitution Art. IV §3 frontmatter snippet validation."""

    def _extract_canonical_yaml_snippet(self, markdown_text: str) -> str:
        blocks = re.findall(r"```yaml\n(.*?)```", markdown_text, flags=re.DOTALL)
        for blk in blocks:
            dedented = textwrap.dedent(blk)
            if "schema_version: 1" in dedented and "memory://notes/spec-123" in dedented:
                return dedented
        raise AssertionError("Canonical schema_version: 1 YAML snippet not found.")

    def test_readme_and_spec_frontmatter_snippets_parse_cleanly(self) -> None:
        readme_text = (_PILLAR_ROOT / "README.md").read_text(encoding="utf-8")
        uri = parse_memory_uri("memory://notes/spec-123")
        readme_snippet = self._extract_canonical_yaml_snippet(readme_text)
        rec = parse_markdown_document(readme_snippet.encode("utf-8"), uri)
        self.assertEqual(rec.meta.schema_version, 1)
        self.assertEqual(rec.meta.kind, "note")
        self.assertEqual(rec.meta.title, "Retry backoff design")
        self.assertEqual(rec.meta.tags, ("architecture", "http"))
        self.assertEqual(rec.meta.author, "cell:workstation/dev-planner")

        spec_path = _PILLAR_ROOT.parent / "docs" / "03-agent-memory-v0.1-spec.md"
        if spec_path.is_file():
            spec_snippet = self._extract_canonical_yaml_snippet(spec_path.read_text(encoding="utf-8"))
            spec_rec = parse_markdown_document(spec_snippet.encode("utf-8"), uri)
            self.assertEqual(spec_rec.meta.uri, rec.meta.uri)
            self.assertEqual(spec_rec.meta.title, rec.meta.title)
            self.assertEqual(spec_rec.meta.tags, rec.meta.tags)


if __name__ == "__main__":
    unittest.main()
