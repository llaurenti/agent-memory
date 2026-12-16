"""Search and listing use-case helpers for MemoryService (pre-RRF floors, active filtering)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import replace

from agent_memory.domain import (
    AccessDeniedError,
    AccessScope,
    ClaimCheckRef,
    DocumentMeta,
    EmbeddingStatus,
    SearchHit,
    SearchMode,
    SearchResponse,
    ValidationError,
    rrf_fuse,
    validate_kind,
    validate_namespace,
    validate_non_negative_float,
    validate_tag,
)
from agent_memory.ports import EmbeddingPort, SearchIndexPort

EmbedSingleFn = Callable[[str], tuple[tuple[float, ...] | None, str, EmbeddingStatus, str]]
FreshLiveBytesFn = Callable[[str], bytes | None]


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_search(
    *,
    index: SearchIndexPort,
    embedder: EmbeddingPort | None,
    embed_single: EmbedSingleFn,
    fresh_live_bytes: FreshLiveBytesFn,
    query: str,
    scope: AccessScope,
    limit: int = 10,
    namespace: str | None = None,
    kind: str | None = None,
    tags: Sequence[str] = (),
    min_bm25: float | None = None,
    min_cosine: float | None = None,
    include_superseded: bool = False,
) -> SearchResponse:
    if not isinstance(query, str):
        raise ValidationError("Query must be a string.")
    if isinstance(limit, bool) or limit < 1:
        raise ValidationError("Limit must be >= 1.")
    if not isinstance(include_superseded, bool):
        raise ValidationError("include_superseded must be a boolean.")
    bm25_floor = validate_non_negative_float(min_bm25, "min_bm25") if min_bm25 is not None else None
    cosine_floor = validate_non_negative_float(min_cosine, "min_cosine") if min_cosine is not None else None
    clean_ns = validate_namespace(namespace) if namespace else None
    clean_kind = validate_kind(kind) if kind else None
    clean_tags = tuple(sorted({validate_tag(t) for t in tags}))
    if not scope.read_scopes:
        raise AccessDeniedError("read_scopes is empty.")

    pool_limit = max(limit * 4, 40)
    raw_bm25 = index.search_bm25(
        query=query,
        scope=scope,
        limit=pool_limit,
        namespace=clean_ns,
        kind=clean_kind,
        tags=clean_tags,
        include_superseded=include_superseded,
    )
    bm25_rows = (
        [(m, sn, sc) for m, sn, sc in raw_bm25 if sc >= bm25_floor]
        if bm25_floor is not None
        else raw_bm25
    )
    by_uri: dict[str, tuple[DocumentMeta, str, float]] = {
        meta.uri: (meta, snippet, score) for meta, snippet, score in bm25_rows
    }
    bm25_uris = [meta.uri for meta, _, _ in bm25_rows]

    search_mode: SearchMode = "bm25"
    degraded = False
    degraded_reason = ""
    vec_indexed = 0
    total_indexed = 0
    candidates: list[tuple[str, float, int | None, int | None]] = []

    if embedder is None:
        _, total_indexed = index.coverage(model="", dims=0)
        candidates = [(m.uri, sc, idx, None) for idx, (m, _, sc) in enumerate(bm25_rows, start=1)]
    else:
        q_vec, q_model, _, q_reason = embed_single(query)
        if q_vec is not None:
            raw_vec = index.search_vectors(
                query_vector=q_vec,
                model=q_model,
                scope=scope,
                limit=pool_limit,
                namespace=clean_ns,
                kind=clean_kind,
                tags=clean_tags,
                include_superseded=include_superseded,
            )
            vec_rows = (
                [(m, sim) for m, sim in raw_vec if sim >= cosine_floor]
                if cosine_floor is not None
                else raw_vec
            )
            for meta, _ in vec_rows:
                by_uri.setdefault(meta.uri, (meta, "", 0.0))
            if bm25_uris or vec_rows:
                candidates = rrf_fuse(bm25_uris, [m.uri for m, _ in vec_rows], k=60, limit=pool_limit)
            search_mode = "hybrid_rrf"
            vec_indexed, total_indexed = index.coverage(model=q_model, dims=len(q_vec))
        else:
            search_mode = "bm25_fallback"
            degraded = True
            degraded_reason = q_reason
            vec_indexed, total_indexed = index.coverage(model=embedder.model, dims=0)
            candidates = [(m.uri, sc, idx, None) for idx, (m, _, sc) in enumerate(bm25_rows, start=1)]

    hits: list[SearchHit] = []
    for cand_uri, score, r_bm25, r_vec in candidates:
        if len(hits) >= limit:
            break
        raw_bytes = fresh_live_bytes(cand_uri)
        if raw_bytes is None:
            continue
        meta, snippet, _ = by_uri[cand_uri]
        hits.append(
            SearchHit(
                claim_check=ClaimCheckRef(uri=cand_uri, sha256=_sha256_hex(raw_bytes)),
                kind=meta.kind,
                title=meta.title,
                tags=meta.tags,
                author=meta.author,
                updated_at=meta.updated_at,
                snippet=snippet,
                score=score,
                bm25_rank=r_bm25,
                vector_rank=r_vec,
            )
        )
    return SearchResponse(
        query=query,
        hits=tuple(hits),
        search_mode=search_mode,
        degraded=degraded,
        degraded_reason=degraded_reason,
        vector_indexed_count=vec_indexed,
        total_indexed_count=total_indexed,
    )


def run_list_documents(
    *,
    index: SearchIndexPort,
    fresh_live_bytes: FreshLiveBytesFn,
    scope: AccessScope,
    namespace: str | None = None,
    kind: str | None = None,
    tags: Sequence[str] = (),
    limit: int = 50,
    include_superseded: bool = False,
) -> list[DocumentMeta]:
    if isinstance(limit, bool) or limit < 1:
        raise ValidationError("Limit must be >= 1.")
    if not isinstance(include_superseded, bool):
        raise ValidationError("include_superseded must be a boolean.")
    clean_ns = validate_namespace(namespace) if namespace else None
    clean_kind = validate_kind(kind) if kind else None
    clean_tags = tuple(sorted({validate_tag(t) for t in tags}))
    if not scope.read_scopes:
        raise AccessDeniedError("read_scopes is empty.")

    rows = index.list_documents(
        scope=scope,
        namespace=clean_ns,
        kind=clean_kind,
        tags=clean_tags,
        limit=max(limit * 4, 40),
        include_superseded=include_superseded,
    )
    live: list[DocumentMeta] = []
    for meta in rows:
        if len(live) >= limit:
            break
        raw_bytes = fresh_live_bytes(meta.uri)
        if raw_bytes is None:
            continue
        live.append(replace(meta, sha256=_sha256_hex(raw_bytes), size_bytes=len(raw_bytes)))
    return live
