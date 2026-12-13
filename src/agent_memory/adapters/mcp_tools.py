"""MCP tool schemas, JSON serializers, and pinned actor/scope dispatcher."""

from __future__ import annotations

from typing import Any

from agent_memory.domain import (
    AccessScope,
    ClaimCheckRef,
    DocumentMeta,
    DocumentRecord,
    PutResult,
    ReindexReport,
    SearchHit,
    SearchResponse,
    ValidationError,
    VerifyResult,
    parse_actor_id,
)
from agent_memory.services import MemoryService


def claim_check_to_dict(ref: ClaimCheckRef) -> dict[str, str]:
    return {"uri": ref.uri, "sha256": ref.sha256, "claim_check": ref.as_fragment()}


def meta_to_dict(meta: DocumentMeta) -> dict[str, Any]:
    return {
        "schema_version": meta.schema_version,
        "uri": meta.uri,
        "kind": meta.kind,
        "title": meta.title,
        "tags": list(meta.tags),
        "author": meta.author,
        "created_at": meta.created_at,
        "updated_at": meta.updated_at,
        "trace_id": meta.trace_id,
        "envelope_id": meta.envelope_id,
        "source_uris": list(meta.source_uris),
        "sha256": meta.sha256,
        "size_bytes": meta.size_bytes,
    }


def record_to_dict(doc: DocumentRecord) -> dict[str, Any]:
    return {
        "meta": meta_to_dict(doc.meta),
        "body": doc.body,
        "extra_frontmatter": [{"key": k, "raw": v} for k, v in doc.extra_frontmatter],
    }


def put_result_to_dict(res: PutResult) -> dict[str, Any]:
    return {
        "claim_check": claim_check_to_dict(res.claim_check),
        "meta": meta_to_dict(res.meta),
        "created": res.created,
        "redactions_applied": res.redactions_applied,
        "redacted_rules": list(res.redacted_rules),
        "embedding_status": res.embedding_status,
        "embedding_reason": res.embedding_reason,
    }


def verify_result_to_dict(res: VerifyResult) -> dict[str, Any]:
    return {
        "uri": res.uri,
        "expected_sha256": res.expected_sha256,
        "actual_sha256": res.actual_sha256,
        "ok": res.ok,
        "size_bytes": res.size_bytes,
    }


def search_hit_to_dict(hit: SearchHit) -> dict[str, Any]:
    return {
        "claim_check": claim_check_to_dict(hit.claim_check),
        "kind": hit.kind,
        "title": hit.title,
        "tags": list(hit.tags),
        "author": hit.author,
        "updated_at": hit.updated_at,
        "snippet": hit.snippet,
        "score": hit.score,
        "bm25_rank": hit.bm25_rank,
        "vector_rank": hit.vector_rank,
    }


def search_response_to_dict(resp: SearchResponse) -> dict[str, Any]:
    return {
        "query": resp.query,
        "hits": [search_hit_to_dict(h) for h in resp.hits],
        "search_mode": resp.search_mode,
        "degraded": resp.degraded,
        "degraded_reason": resp.degraded_reason,
        "vector_indexed_count": resp.vector_indexed_count,
        "total_indexed_count": resp.total_indexed_count,
    }


def reindex_report_to_dict(rep: ReindexReport) -> dict[str, Any]:
    return {
        "indexed": rep.indexed,
        "skipped": rep.skipped,
        "warnings": list(rep.warnings),
        "embedding_status": rep.embedding_status,
    }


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
        "description": "Search scoped memory documents via BM25 or hybrid RRF with on-disk freshness check.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
                "namespace": {"type": "string"},
                "kind": {"type": "string", "enum": ["note", "session", "decision", "artifact"]},
                "tags": {"type": "array", "items": {"type": "string"}},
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


def _opt_str_list(args: dict[str, Any], key: str) -> list[str]:
    val = args.get(key)
    if val is None:
        return []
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
            )
            return put_result_to_dict(res)

        if name == "memory_get":
            doc = self._service.get(
                uri=_req_str(args, "uri"),
                scope=self._scope,
                expected_sha256=_opt_str_or_none(args, "expected_sha256"),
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
            )
            return search_response_to_dict(resp)

        if name == "memory_list":
            metas = self._service.list_documents(
                scope=self._scope,
                namespace=_opt_str_or_none(args, "namespace"),
                kind=_opt_str_or_none(args, "kind"),
                tags=_opt_str_list(args, "tags"),
                limit=_opt_int(args, "limit", 50),
            )
            return {"documents": [meta_to_dict(m) for m in metas]}

        if name == "memory_delete":
            deleted = self._service.delete(
                uri=_req_str(args, "uri"),
                scope=self._scope,
                expected_sha256=_opt_str_or_none(args, "expected_sha256"),
            )
            return {"uri": _req_str(args, "uri"), "deleted": deleted}

        raise ValidationError(f"Unknown MCP tool: {name!r}")
