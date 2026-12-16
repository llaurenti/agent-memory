"""Deterministic JSON serializers for agent-memory domain objects (CLI and MCP)."""

from __future__ import annotations

from typing import Any

from agent_memory.domain import (
    ClaimCheckRef,
    DocumentMeta,
    DocumentRecord,
    PutResult,
    ReindexReport,
    SearchHit,
    SearchResponse,
    UsageStatsRow,
    VerifyResult,
)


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
        "pinned": meta.pinned,
        "status": meta.status,
        "supersedes": list(meta.supersedes),
        "superseded_by": meta.superseded_by,
        "code_refs": list(meta.code_refs),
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
        "checked_only": rep.checked_only,
        "indexes_written": list(rep.indexes_written),
        "usage_events_projected": rep.usage_events_projected,
    }


def usage_stats_row_to_dict(row: UsageStatsRow) -> dict[str, Any]:
    return {
        "uri": row.uri,
        "inject_count": row.inject_count,
        "fetch_count": row.fetch_count,
        "cite_count": row.cite_count,
        "last_used_at": row.last_used_at,
    }
