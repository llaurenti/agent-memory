"""MCP tool schemas and pinned actor/scope dispatcher."""

from __future__ import annotations

from typing import Any

from agent_memory.adapters.serializers import (
    claim_check_to_dict,
    meta_to_dict,
    put_result_to_dict,
    record_to_dict,
    reindex_report_to_dict,
    search_hit_to_dict,
    search_response_to_dict,
    usage_stats_row_to_dict,
    verify_result_to_dict,
)
from agent_memory.domain import AccessScope, ValidationError, parse_actor_id
from agent_memory.services import MemoryService

__all__ = [
    "MCP_TOOLS",
    "McpToolDispatcher",
    "claim_check_to_dict",
    "meta_to_dict",
    "put_result_to_dict",
    "record_to_dict",
    "reindex_report_to_dict",
    "search_hit_to_dict",
    "search_response_to_dict",
    "usage_stats_row_to_dict",
    "verify_result_to_dict",
]

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "memory_put",
        "description": "Write or update a scoped Markdown memory document (secret-scrubbed, Claim-Check SHA-256).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "uri": {"type": "string"},
                "kind": {"type": "string", "enum": ["note", "session", "decision", "artifact"]},
                "title": {"type": "string"},
                "body": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "trace_id": {"type": "string"},
                "envelope_id": {"type": "string"},
                "source_uris": {"type": "array", "items": {"type": "string"}},
                "expected_sha256": {"type": "string"},
                "pinned": {"type": "boolean", "default": False},
                "status": {"type": "string", "enum": ["active", "superseded"], "default": "active"},
                "supersedes": {"type": "array", "items": {"type": "string"}},
                "superseded_by": {"type": "string"},
                "code_refs": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["uri", "kind", "title", "body"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_get",
        "description": "Read a scoped Markdown memory document from disk with optional SHA-256 verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "uri": {"type": "string"},
                "expected_sha256": {"type": "string"},
                "no_track": {"type": "boolean", "default": False},
                "trace_id": {"type": "string"},
            },
            "required": ["uri"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_verify",
        "description": "Verify on-disk SHA-256 Claim-Check digest for a scoped memory URI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "uri": {"type": "string"},
                "expected_sha256": {"type": "string"},
            },
            "required": ["uri", "expected_sha256"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_search",
        "description": "Search scoped memory documents via BM25 or hybrid RRF with pre-RRF relevance floors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
                "namespace": {"type": "string"},
                "kind": {"type": "string", "enum": ["note", "session", "decision", "artifact"]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "min_bm25": {"type": "number"},
                "min_cosine": {"type": "number"},
                "include_superseded": {"type": "boolean", "default": False},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_list",
        "description": "List scoped memory documents ordered by updated_at DESC with on-disk freshness check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string"},
                "kind": {"type": "string", "enum": ["note", "session", "decision", "artifact"]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "default": 50},
                "include_superseded": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_delete",
        "description": "Delete a scoped memory document with optional compare-and-swap SHA-256 precondition.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "uri": {"type": "string"},
                "expected_sha256": {"type": "string"},
            },
            "required": ["uri"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_stats",
        "description": "Query projected per-URI usage counters from the disposable index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 50},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_record_inject",
        "description": "Append usage telemetry 'inject' events for scoped memory URIs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "uris": {"type": "array", "items": {"type": "string"}},
                "trace_id": {"type": "string"},
            },
            "required": ["uris"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_record_cite",
        "description": "Append usage telemetry 'cite' events for scoped memory URIs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "uris": {"type": "array", "items": {"type": "string"}},
                "trace_id": {"type": "string"},
            },
            "required": ["uris"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_read_index",
        "description": "Read deterministic <namespace>/INDEX.md (enforces full-namespace read_scopes ACL).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string"},
            },
            "required": ["namespace"],
            "additionalProperties": False,
        },
    },
]

_ALLOWED_TOOL_KEYS: dict[str, frozenset[str]] = {
    t["name"]: frozenset(t["inputSchema"]["properties"].keys()) for t in MCP_TOOLS
}


def _req_str(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str):
        raise ValidationError(f"Argument {key!r} must be a string.")
    return val


def _opt_str(args: dict[str, Any], key: str, default: str = "") -> str:
    val = args.get(key)
    if val is None:
        return default
    if not isinstance(val, str):
        raise ValidationError(f"Argument {key!r} must be a string.")
    return val


def _opt_str_or_none(args: dict[str, Any], key: str) -> str | None:
    val = args.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValidationError(f"Argument {key!r} must be a string.")
    return val


def _opt_int(args: dict[str, Any], key: str, default: int) -> int:
    val = args.get(key)
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValidationError(f"Argument {key!r} must be an integer.")
    return val


def _opt_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    val = args.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValidationError(f"Argument {key!r} must be a boolean.")
    return val


def _opt_float_or_none(args: dict[str, Any], key: str) -> float | None:
    val = args.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValidationError(f"Argument {key!r} must be a number.")
    return float(val)


def _opt_str_list(args: dict[str, Any], key: str) -> list[str]:
    val = args.get(key)
    if val is None:
        return []
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValidationError(f"Argument {key!r} must be a list of strings.")
    return list(val)


def _req_str_list(args: dict[str, Any], key: str) -> list[str]:
    val = args.get(key)
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValidationError(f"Argument {key!r} must be a list of strings.")
    return list(val)


class McpToolDispatcher:
    """Dispatches MCP tools with startup-pinned actor identity and AccessScope."""

    def __init__(self, service: MemoryService, *, actor: str, scope: AccessScope) -> None:
        self._service = service
        self._actor = parse_actor_id(actor)
        if not scope.read_scopes and not scope.write_scopes:
            raise ValidationError("MCP server requires at least one --read-scope or --write-scope.")
        self._scope = scope

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        allowed = _ALLOWED_TOOL_KEYS.get(name)
        if allowed is None:
            raise ValidationError(f"Unknown MCP tool: {name!r}")
        unknown = sorted(set(args.keys()) - allowed)
        if unknown:
            raise ValidationError(
                f"Unsupported/disallowed argument(s) for {name}: {', '.join(unknown)}"
            )

        if name == "memory_put":
            res = self._service.put(
                uri=_req_str(args, "uri"),
                kind=_req_str(args, "kind"),
                title=_req_str(args, "title"),
                body=_req_str(args, "body"),
                author=self._actor,
                scope=self._scope,
                tags=_opt_str_list(args, "tags"),
                trace_id=_opt_str(args, "trace_id", ""),
                envelope_id=_opt_str(args, "envelope_id", ""),
                source_uris=_opt_str_list(args, "source_uris"),
                expected_sha256=_opt_str_or_none(args, "expected_sha256"),
                pinned=_opt_bool(args, "pinned", False),
                status=_opt_str(args, "status", "active"),
                supersedes=_opt_str_list(args, "supersedes"),
                superseded_by=_opt_str(args, "superseded_by", ""),
                code_refs=_opt_str_list(args, "code_refs"),
            )
            return put_result_to_dict(res)

        if name == "memory_get":
            doc = self._service.get(
                uri=_req_str(args, "uri"),
                scope=self._scope,
                expected_sha256=_opt_str_or_none(args, "expected_sha256"),
                track=not _opt_bool(args, "no_track", False),
                actor=self._actor,
                trace_id=_opt_str(args, "trace_id", ""),
            )
            return {"document": record_to_dict(doc)}

        if name == "memory_verify":
            ver = self._service.verify(
                uri=_req_str(args, "uri"),
                expected_sha256=_req_str(args, "expected_sha256"),
                scope=self._scope,
            )
            return verify_result_to_dict(ver)

        if name == "memory_search":
            resp = self._service.search(
                query=_req_str(args, "query"),
                scope=self._scope,
                limit=_opt_int(args, "limit", 10),
                namespace=_opt_str_or_none(args, "namespace"),
                kind=_opt_str_or_none(args, "kind"),
                tags=_opt_str_list(args, "tags"),
                min_bm25=_opt_float_or_none(args, "min_bm25"),
                min_cosine=_opt_float_or_none(args, "min_cosine"),
                include_superseded=_opt_bool(args, "include_superseded", False),
            )
            return search_response_to_dict(resp)

        if name == "memory_list":
            metas = self._service.list_documents(
                scope=self._scope,
                namespace=_opt_str_or_none(args, "namespace"),
                kind=_opt_str_or_none(args, "kind"),
                tags=_opt_str_list(args, "tags"),
                limit=_opt_int(args, "limit", 50),
                include_superseded=_opt_bool(args, "include_superseded", False),
            )
            return {"documents": [meta_to_dict(m) for m in metas]}

        if name == "memory_delete":
            deleted = self._service.delete(
                uri=_req_str(args, "uri"),
                scope=self._scope,
                expected_sha256=_opt_str_or_none(args, "expected_sha256"),
            )
            return {"uri": _req_str(args, "uri"), "deleted": deleted}

        if name == "memory_stats":
            rows = self._service.stats(scope=self._scope, limit=_opt_int(args, "limit", 50))
            return {"stats": [usage_stats_row_to_dict(r) for r in rows]}

        if name in {"memory_record_inject", "memory_record_cite"}:
            op = "inject" if name == "memory_record_inject" else "cite"
            uris = _req_str_list(args, "uris")
            count = self._service.record_usage(
                op=op,
                uris=uris,
                actor=self._actor,
                scope=self._scope,
                trace_id=_opt_str(args, "trace_id", ""),
            )
            return {"op": op, "recorded": count, "uris": uris}

        if name == "memory_read_index":
            ns = _req_str(args, "namespace")
            content = self._service.read_index(namespace=ns, scope=self._scope)
            return {"namespace": ns, "content": content}

        raise ValidationError(f"Unknown MCP tool: {name!r}")
