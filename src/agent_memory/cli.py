"""CLI composition root wiring MarkdownVaultStore, SqliteSearchIndex, UsageLog, and MCP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent_memory.adapters.embedding_http import HttpEmbeddingClient
from agent_memory.adapters.markdown_store import MarkdownVaultStore
from agent_memory.adapters.mcp_stdio import McpStdioServer
from agent_memory.adapters.mcp_tools import McpToolDispatcher
from agent_memory.adapters.sanitizer_regex import RegexSanitizer
from agent_memory.adapters.serializers import (
    meta_to_dict,
    put_result_to_dict,
    record_to_dict,
    reindex_report_to_dict,
    search_response_to_dict,
    usage_stats_row_to_dict,
    verify_result_to_dict,
)
from agent_memory.adapters.sqlite_index import SqliteSearchIndex
from agent_memory.adapters.usage_log import JsonlUsageLog
from agent_memory.domain import (
    DEFAULT_INDEX_CAP_BYTES,
    DEFAULT_INDEX_CAP_LINES,
    AccessScope,
    AgentMemoryError,
    ValidationError,
    split_claim_check_arg,
)
from agent_memory.services import MemoryService


class _SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


def _mod_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_vault_path() -> Path:
    env_val = os.environ.get("AGENT_MEMORY_VAULT", "").strip()
    return Path(env_val).expanduser().resolve() if env_val else _mod_root() / "var" / "vault"


def _default_index_path() -> Path:
    env_val = os.environ.get("AGENT_MEMORY_INDEX", "").strip()
    return Path(env_val).expanduser().resolve() if env_val else _mod_root() / "var" / "index.sqlite"


def _default_usage_log_path(vault_path: Path) -> Path:
    env_val = os.environ.get("AGENT_MEMORY_USAGE_LOG", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    resolved = vault_path.expanduser().resolve()
    if resolved.parent.name == "var":
        return resolved.parent / "usage.jsonl"
    return resolved.parent / "var" / "usage.jsonl"


def _add_shared_flags(parser: argparse.ArgumentParser, *, is_sub: bool) -> None:
    pfx = "sub_" if is_sub else ""
    parser.add_argument("--vault", type=Path, default=None, dest=f"{pfx}vault", help="Markdown vault dir.")
    parser.add_argument("--index", type=Path, default=None, dest=f"{pfx}index", help="SQLite index path.")
    parser.add_argument(
        "--usage-log",
        type=Path,
        default=None,
        dest=f"{pfx}usage_log",
        help="Usage JSONL log path (default: AGENT_MEMORY_USAGE_LOG or var/usage.jsonl outside vault).",
    )
    parser.add_argument(
        "--read-scope", action="append", default=[], dest=f"{pfx}read_scopes", help="Read scope pattern."
    )
    parser.add_argument(
        "--write-scope", action="append", default=[], dest=f"{pfx}write_scopes", help="Write scope pattern."
    )
    parser.add_argument("--embed-url", default=None, dest=f"{pfx}embed_url", help="Loopback embedding URL.")
    parser.add_argument("--embed-model", default=None, dest=f"{pfx}embed_model", help="Embedding model name.")
    parser.add_argument("--json", action="store_true", default=False, dest=f"{pfx}as_json", help="JSON output.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-memory",
        description="Git-backed Markdown memory vault, FTS5/RRF search, and runner-pinned stdio MCP.",
    )
    _add_shared_flags(parser, is_sub=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p_put = sub.add_parser("put", help="Write or update a Markdown memory document.")
    p_put.add_argument("--uri", required=True, help="Canonical memory://<ns>/<path> URI.")
    p_put.add_argument("--kind", required=True, choices=["note", "session", "decision", "artifact"])
    p_put.add_argument("--title", required=True, help="Document title.")
    p_put.add_argument("--author", default=None, help="Actor ID (or AGENT_MEMORY_ACTOR).")
    body_grp = p_put.add_mutually_exclusive_group(required=True)
    body_grp.add_argument("--body", default=None, help="Markdown body text (use '-' for stdin).")
    body_grp.add_argument("--body-file", type=Path, default=None, help="Read Markdown body from UTF-8 file.")
    p_put.add_argument("--tag", action="append", default=[], dest="tags", help="Document tag (repeatable).")
    p_put.add_argument("--trace", default="", help="Optional trace_id.")
    p_put.add_argument("--envelope", default="", help="Optional envelope_id.")
    p_put.add_argument("--source-uri", action="append", default=[], dest="source_uris", help="Provenance URI.")
    p_put.add_argument("--pinned", action="store_true", default=False, help="Mark document pinned.")
    p_put.add_argument("--status", default="active", choices=["active", "superseded"], help="Lifecycle status.")
    p_put.add_argument("--supersedes", action="append", default=[], dest="supersedes", help="Superseded URI.")
    p_put.add_argument("--superseded-by", default="", dest="superseded_by", help="Replacement URI.")
    p_put.add_argument("--code-ref", action="append", default=[], dest="code_refs", help="Repo-relative path.")
    cas_grp = p_put.add_mutually_exclusive_group()
    cas_grp.add_argument("--if-match", default=None, dest="if_match", help="CAS expected SHA-256.")
    cas_grp.add_argument("--create-only", action="store_true", default=False, help="Fail if document exists.")
    _add_shared_flags(p_put, is_sub=True)

    p_get = sub.add_parser("get", help="Read a Markdown document from disk.")
    p_get.add_argument("uri", help="Canonical URI (or URI#sha256=HEX).")
    p_get.add_argument("--sha256", default=None, help="Optional expected 64-hex SHA-256 digest.")
    p_get.add_argument("--no-track", action="store_true", default=False, help="Do not append usage event.")
    p_get.add_argument("--actor", default="", help="Optional actor ID for usage log.")
    p_get.add_argument("--trace", default="", help="Optional trace_id for usage log.")
    _add_shared_flags(p_get, is_sub=True)

    p_verify = sub.add_parser("verify", help="Verify on-disk SHA-256 digest.")
    p_verify.add_argument("uri", help="Canonical URI (or URI#sha256=HEX).")
    p_verify.add_argument("--sha256", default=None, help="Expected 64-hex SHA-256 (required unless in fragment).")
    _add_shared_flags(p_verify, is_sub=True)

    p_search = sub.add_parser("search", help="Search scoped documents (BM25 or hybrid RRF).")
    p_search.add_argument("query", help="Search query string.")
    p_search.add_argument("--limit", type=int, default=10, help="Maximum hits (default: 10).")
    p_search.add_argument("--namespace", default=None, help="Filter by namespace.")
    p_search.add_argument("--kind", default=None, choices=["note", "session", "decision", "artifact"])
    p_search.add_argument("--tag", action="append", default=[], dest="tags", help="Filter by tag (repeatable).")
    p_search.add_argument("--min-bm25", type=float, default=None, dest="min_bm25", help="Pre-RRF BM25 floor.")
    p_search.add_argument("--min-cosine", type=float, default=None, dest="min_cosine", help="Pre-RRF cosine floor.")
    p_search.add_argument("--include-superseded", action="store_true", default=False, dest="include_superseded")
    _add_shared_flags(p_search, is_sub=True)

    p_list = sub.add_parser("list", help="List scoped documents ordered by updated_at DESC.")
    p_list.add_argument("--namespace", default=None, help="Filter by namespace.")
    p_list.add_argument("--kind", default=None, choices=["note", "session", "decision", "artifact"])
    p_list.add_argument("--tag", action="append", default=[], dest="tags", help="Filter by tag (repeatable).")
    p_list.add_argument("--limit", type=int, default=50, help="Maximum results (default: 50).")
    p_list.add_argument("--include-superseded", action="store_true", default=False, dest="include_superseded")
    _add_shared_flags(p_list, is_sub=True)

    p_index = sub.add_parser("index", help="Read deterministic <namespace>/INDEX.md.")
    p_index.add_argument("namespace", help="Namespace to read INDEX.md for.")
    _add_shared_flags(p_index, is_sub=True)

    p_del = sub.add_parser("delete", help="Delete a scoped document.")
    p_del.add_argument("uri", help="Canonical URI.")
    p_del.add_argument("--if-match", default=None, dest="if_match", help="Optional CAS expected SHA-256.")
    _add_shared_flags(p_del, is_sub=True)

    p_reindex = sub.add_parser("reindex", help="Rebuild disposable SQLite index, INDEX.md, and usage stats.")
    p_reindex.add_argument("--check", action="store_true", default=False, help="Validate without mutating disk.")
    p_reindex.add_argument("--index-cap-lines", type=int, default=DEFAULT_INDEX_CAP_LINES, dest="index_cap_lines")
    p_reindex.add_argument("--index-cap-bytes", type=int, default=DEFAULT_INDEX_CAP_BYTES, dest="index_cap_bytes")
    _add_shared_flags(p_reindex, is_sub=True)

    for cmd_name, help_text in (
        ("record-inject", "Append usage telemetry 'inject' events."),
        ("record-cite", "Append usage telemetry 'cite' events."),
    ):
        p_rec = sub.add_parser(cmd_name, help=help_text)
        p_rec.add_argument("--actor", default=None, help="Actor ID (or AGENT_MEMORY_ACTOR).")
        p_rec.add_argument("--trace", default="", help="Optional trace_id.")
        p_rec.add_argument("--uri", action="append", required=True, dest="uris", help="Memory URI (repeatable).")
        _add_shared_flags(p_rec, is_sub=True)

    p_stats = sub.add_parser("stats", help="Query projected usage stats from disposable index.")
    p_stats.add_argument("--limit", type=int, default=50, help="Maximum rows (default: 50).")
    _add_shared_flags(p_stats, is_sub=True)

    p_mcp = sub.add_parser("mcp", help="Run runner-pinned JSON-RPC 2.0 stdio MCP server.")
    p_mcp.add_argument("--actor", default=None, help="Pinned actor ID (or AGENT_MEMORY_ACTOR).")
    _add_shared_flags(p_mcp, is_sub=True)

    return parser


def _resolve_body(args: argparse.Namespace) -> str:
    if args.body_file is not None:
        return args.body_file.read_text(encoding="utf-8")
    if args.body == "-":
        return sys.stdin.read()
    return str(args.body)


def _merge_sha256_arg(raw_uri: str, flag_sha: str | None) -> tuple[str, str | None]:
    uri, frag_sha = split_claim_check_arg(raw_uri)
    if frag_sha and flag_sha and frag_sha.lower() != flag_sha.strip().lower():
        raise ValidationError("Conflicting SHA-256 digests in URI fragment and --sha256 flag.")
    return (uri, frag_sha or flag_sha)


def _print_json(obj: object) -> None:
    print(json.dumps(obj, indent=2))


def _dispatch(
    args: argparse.Namespace,
    service: MemoryService,
    scope: AccessScope,
    as_json: bool,
) -> int:
    cmd = args.command
    if cmd == "put":
        actor = args.author or os.environ.get("AGENT_MEMORY_ACTOR", "").strip()
        if not actor:
            raise ValidationError("Missing --author (or AGENT_MEMORY_ACTOR).")
        expected_sha = "" if args.create_only else args.if_match
        res = service.put(
            uri=args.uri,
            kind=args.kind,
            title=args.title,
            body=_resolve_body(args),
            author=actor,
            scope=scope,
            tags=args.tags,
            trace_id=args.trace,
            envelope_id=args.envelope,
            source_uris=args.source_uris,
            expected_sha256=expected_sha,
            pinned=args.pinned,
            status=args.status,
            supersedes=args.supersedes,
            superseded_by=args.superseded_by,
            code_refs=args.code_refs,
        )
        if as_json:
            _print_json(put_result_to_dict(res))
        else:
            print(res.claim_check.as_fragment())
        return 0

    if cmd == "get":
        uri, expected = _merge_sha256_arg(args.uri, args.sha256)
        actor = args.actor or os.environ.get("AGENT_MEMORY_ACTOR", "").strip()
        doc = service.get(
            uri=uri,
            scope=scope,
            expected_sha256=expected,
            track=not args.no_track,
            actor=actor,
            trace_id=args.trace,
        )
        if as_json:
            _print_json(record_to_dict(doc))
        else:
            print(f"{doc.meta.uri}#sha256={doc.meta.sha256}\n\n{doc.body}")
        return 0

    if cmd == "verify":
        uri, expected = _merge_sha256_arg(args.uri, args.sha256)
        if not expected:
            raise ValidationError("verify requires --sha256 or '#sha256=HEX' URI fragment.")
        ver = service.verify(uri=uri, expected_sha256=expected, scope=scope)
        if as_json:
            _print_json(verify_result_to_dict(ver))
        else:
            print(f"{'OK' if ver.ok else 'MISMATCH'}: {ver.uri} sha256={ver.actual_sha256}")
        return 0 if ver.ok else 2

    if cmd == "search":
        resp = service.search(
            query=args.query,
            scope=scope,
            limit=args.limit,
            namespace=args.namespace,
            kind=args.kind,
            tags=args.tags,
            min_bm25=args.min_bm25,
            min_cosine=args.min_cosine,
            include_superseded=args.include_superseded,
        )
        if as_json:
            _print_json(search_response_to_dict(resp))
        else:
            for hit in resp.hits:
                print(f"{hit.claim_check.as_fragment()}  {hit.title}")
        return 0

    if cmd == "list":
        metas = service.list_documents(
            scope=scope,
            namespace=args.namespace,
            kind=args.kind,
            tags=args.tags,
            limit=args.limit,
            include_superseded=args.include_superseded,
        )
        if as_json:
            _print_json({"documents": [meta_to_dict(m) for m in metas]})
        else:
            for meta in metas:
                print(f"{meta.uri}#sha256={meta.sha256}  {meta.title}")
        return 0

    if cmd == "index":
        content = service.read_index(namespace=args.namespace, scope=scope)
        if as_json:
            _print_json({"namespace": args.namespace, "content": content})
        else:
            print(content, end="")
        return 0

    if cmd == "delete":
        deleted = service.delete(uri=args.uri, scope=scope, expected_sha256=args.if_match)
        if as_json:
            _print_json({"uri": args.uri, "deleted": deleted})
        else:
            print(f"deleted={deleted} {args.uri}")
        return 0

    if cmd == "reindex":
        rep = service.reindex(
            scope=scope,
            check_only=args.check,
            index_cap_lines=args.index_cap_lines,
            index_cap_bytes=args.index_cap_bytes,
        )
        if as_json:
            _print_json(reindex_report_to_dict(rep))
        else:
            print(
                f"indexed={rep.indexed} skipped={rep.skipped} "
                f"checked_only={rep.checked_only} embedding_status={rep.embedding_status}"
            )
        if args.check and (rep.skipped > 0 or len(rep.warnings) > 0):
            return 2
        return 0

    if cmd in {"record-inject", "record-cite"}:
        actor = args.actor or os.environ.get("AGENT_MEMORY_ACTOR", "").strip()
        if not actor:
            raise ValidationError("Missing --actor (or AGENT_MEMORY_ACTOR).")
        op = "inject" if cmd == "record-inject" else "cite"
        count = service.record_usage(op=op, uris=args.uris, actor=actor, scope=scope, trace_id=args.trace)
        if as_json:
            _print_json({"op": op, "recorded": count, "uris": list(args.uris)})
        else:
            print(f"recorded={count} op={op}")
        return 0

    if cmd == "stats":
        rows = service.stats(scope=scope, limit=args.limit)
        if as_json:
            _print_json({"stats": [usage_stats_row_to_dict(r) for r in rows]})
        else:
            for r in rows:
                print(
                    f"{r.uri}  inject={r.inject_count} fetch={r.fetch_count} "
                    f"cite={r.cite_count} last_used={r.last_used_at}"
                )
        return 0

    if cmd == "mcp":
        actor = args.actor or os.environ.get("AGENT_MEMORY_ACTOR", "").strip()
        dispatcher = McpToolDispatcher(service, actor=actor, scope=scope)
        McpStdioServer(dispatcher).serve()
        return 0

    raise ValidationError(f"Unhandled command: {cmd}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.as_json or getattr(args, "sub_as_json", False))

    vault_path = (getattr(args, "sub_vault", None) or args.vault or _default_vault_path()).expanduser().resolve()
    index_path = (getattr(args, "sub_index", None) or args.index or _default_index_path()).expanduser().resolve()
    usage_log_arg = getattr(args, "sub_usage_log", None) or args.usage_log
    usage_log_path = (
        usage_log_arg.expanduser().resolve() if usage_log_arg is not None else _default_usage_log_path(vault_path)
    )
    read_scopes = tuple(args.read_scopes) + tuple(getattr(args, "sub_read_scopes", []))
    write_scopes = tuple(args.write_scopes) + tuple(getattr(args, "sub_write_scopes", []))
    embed_url = (
        getattr(args, "sub_embed_url", None)
        or args.embed_url
        or os.environ.get("AGENT_MEMORY_EMBED_URL", "").strip()
        or None
    )
    embed_model = (
        getattr(args, "sub_embed_model", None)
        or args.embed_model
        or os.environ.get("AGENT_MEMORY_EMBED_MODEL", "").strip()
        or None
    )

    index: SqliteSearchIndex | None = None
    try:
        scope = AccessScope(read_scopes=read_scopes, write_scopes=write_scopes)
        embedder: HttpEmbeddingClient | None = None
        if embed_url or embed_model:
            if not (embed_url and embed_model):
                raise ValidationError("Both --embed-url and --embed-model are required together.")
            embedder = HttpEmbeddingClient(embed_url, embed_model)

        store = MarkdownVaultStore(vault_path)
        index = SqliteSearchIndex(index_path)
        usage_log = JsonlUsageLog(usage_log_path, vault_root=vault_path)
        service = MemoryService(
            store,
            index,
            RegexSanitizer(),
            _SystemClock(),
            embedder=embedder,
            usage_log=usage_log,
        )
        return _dispatch(args, service, scope, as_json)
    except (AgentMemoryError, OSError, ValueError) as exc:
        if as_json:
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        else:
            print(f"agent-memory: error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if as_json:
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        else:
            print(f"agent-memory: internal error: {exc}", file=sys.stderr)
        return 1
    finally:
        if index is not None:
            index.close()
