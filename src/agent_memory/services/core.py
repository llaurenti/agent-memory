"""Core MemoryService application orchestrator."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

from agent_memory.domain import (
    DEFAULT_INDEX_CAP_BYTES,
    DEFAULT_INDEX_CAP_LINES,
    DEFAULT_MAX_DOCUMENT_BYTES,
    AccessDeniedError,
    AccessScope,
    DocumentMeta,
    DocumentNotFoundError,
    DocumentRecord,
    EmbeddingStatus,
    IntegrityError,
    MemoryUri,
    PreconditionFailedError,
    PutResult,
    ReindexReport,
    SearchResponse,
    SecretGateError,
    UsageEvent,
    UsageStatsRow,
    ValidationError,
    VerifyResult,
    format_utc_iso,
    normalize_vector,
    parse_actor_id,
    parse_memory_uri,
    validate_namespace,
    validate_optional_id,
    validate_sha256,
    validate_usage_op,
)
from agent_memory.ports import (
    ClockPort,
    DocumentStorePort,
    EmbeddingPort,
    SanitizerPort,
    SearchIndexPort,
    UsageLogPort,
)
from agent_memory.services.maintenance import run_reindex
from agent_memory.services.search_ops import run_list_documents, run_search
from agent_memory.services.write_ops import run_put


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MemoryService:
    """Pure application service orchestrating Markdown vault, secret gate, index, and usage log."""

    def __init__(
        self,
        store: DocumentStorePort,
        index: SearchIndexPort,
        sanitizer: SanitizerPort,
        clock: ClockPort,
        *,
        embedder: EmbeddingPort | None = None,
        usage_log: UsageLogPort | None = None,
        max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
    ) -> None:
        self._store = store
        self._index = index
        self._sanitizer = sanitizer
        self._clock = clock
        self._embedder = embedder
        self._usage_log = usage_log
        self._max_bytes = max_document_bytes

    def _scrub_text(self, value: str, field_name: str) -> tuple[str, int, tuple[str, ...]]:
        try:
            res = self._sanitizer.scrub(value)
            residue = self._sanitizer.has_secrets(res.text)
        except Exception as exc:
            raise SecretGateError(f"Secret gate failed on {field_name}: {type(exc).__name__}") from exc
        if residue:
            raise SecretGateError(f"Secret residue remained after scrubbing {field_name}.")
        return (res.text, res.redaction_count, res.rules_triggered)

    def _verify_clean(self, text: str, label: str) -> None:
        try:
            dirty = self._sanitizer.has_secrets(text)
        except Exception as exc:
            raise SecretGateError(f"Secret verification failed on {label}: {type(exc).__name__}") from exc
        if dirty:
            raise SecretGateError(f"Unredacted secret detected in {label}.")

    def _embed_single(self, text: str) -> tuple[tuple[float, ...] | None, str, EmbeddingStatus, str]:
        if self._embedder is None:
            return (None, "", "disabled", "")
        try:
            vectors = self._embedder.embed([text])
            if len(vectors) != 1:
                raise ValidationError(f"Expected 1 embedding vector, got {len(vectors)}.")
            return (normalize_vector(vectors[0]), self._embedder.model, "indexed", "")
        except Exception as exc:
            return (None, "", "degraded", f"{type(exc).__name__}: {exc}")

    def _fresh_live_bytes(self, uri_str: str) -> bytes | None:
        parsed_uri: MemoryUri = parse_memory_uri(uri_str)
        try:
            raw_bytes = self._store.read_raw_bytes(parsed_uri)
        except ValidationError:
            raw_bytes = None
        if raw_bytes is None:
            self._index.delete(uri_str)
            return None
        return raw_bytes

    def put(
        self,
        *,
        uri: str,
        kind: str,
        title: str,
        body: str,
        author: str,
        scope: AccessScope,
        tags: Sequence[str] = (),
        trace_id: str = "",
        envelope_id: str = "",
        source_uris: Sequence[str] = (),
        expected_sha256: str | None = None,
        pinned: bool = False,
        status: str = "active",
        supersedes: Sequence[str] = (),
        superseded_by: str = "",
        code_refs: Sequence[str] = (),
    ) -> PutResult:
        return run_put(
            store=self._store,
            index=self._index,
            clock=self._clock,
            max_bytes=self._max_bytes,
            scrub_text=self._scrub_text,
            verify_clean=self._verify_clean,
            embed_single=self._embed_single,
            uri=uri,
            kind=kind,
            title=title,
            body=body,
            author=author,
            scope=scope,
            tags=tags,
            trace_id=trace_id,
            envelope_id=envelope_id,
            source_uris=source_uris,
            expected_sha256=expected_sha256,
            pinned=pinned,
            status=status,
            supersedes=supersedes,
            superseded_by=superseded_by,
            code_refs=code_refs,
        )

    def get(
        self,
        *,
        uri: str,
        scope: AccessScope,
        expected_sha256: str | None = None,
        track: bool = True,
        actor: str = "",
        trace_id: str = "",
    ) -> DocumentRecord:
        parsed_uri = parse_memory_uri(uri)
        norm_expected = validate_sha256(expected_sha256) if expected_sha256 is not None else None
        if not isinstance(track, bool):
            raise ValidationError("track must be a boolean.")
        clean_actor = parse_actor_id(actor) if actor else "system:local"
        clean_trace = validate_optional_id(trace_id, "trace_id")
        if not scope.can_read(parsed_uri):
            raise AccessDeniedError(f"Read scope denies {parsed_uri.raw}")
        loaded = self._store.read_document(parsed_uri)
        if loaded is None:
            raise DocumentNotFoundError(f"Document not found: {parsed_uri.raw}")
        doc, raw_bytes = loaded
        actual_sha = _sha256_hex(raw_bytes)
        if norm_expected is not None and actual_sha != norm_expected:
            raise IntegrityError(
                f"SHA-256 mismatch for {parsed_uri.raw}: expected {norm_expected}, got {actual_sha}."
            )
        if track and self._usage_log is not None:
            self._usage_log.append(
                UsageEvent(
                    ts=format_utc_iso(self._clock.now()),
                    op="get",
                    uri=parsed_uri.raw,
                    actor=clean_actor,
                    trace_id=clean_trace,
                )
            )
        fresh_meta = replace(doc.meta, sha256=actual_sha, size_bytes=len(raw_bytes))
        return DocumentRecord(meta=fresh_meta, body=doc.body, extra_frontmatter=doc.extra_frontmatter)

    def verify(self, *, uri: str, expected_sha256: str, scope: AccessScope) -> VerifyResult:
        parsed_uri = parse_memory_uri(uri)
        norm_expected = validate_sha256(expected_sha256)
        if not scope.can_read(parsed_uri):
            raise AccessDeniedError(f"Read scope denies {parsed_uri.raw}")
        raw_bytes = self._store.read_raw_bytes(parsed_uri)
        if raw_bytes is None:
            raise DocumentNotFoundError(f"Document not found: {parsed_uri.raw}")
        actual_sha = _sha256_hex(raw_bytes)
        return VerifyResult(
            uri=parsed_uri.raw,
            expected_sha256=norm_expected,
            actual_sha256=actual_sha,
            ok=(actual_sha == norm_expected),
            size_bytes=len(raw_bytes),
        )

    def search(
        self,
        *,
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
        return run_search(
            index=self._index,
            embedder=self._embedder,
            embed_single=self._embed_single,
            fresh_live_bytes=self._fresh_live_bytes,
            query=query,
            scope=scope,
            limit=limit,
            namespace=namespace,
            kind=kind,
            tags=tags,
            min_bm25=min_bm25,
            min_cosine=min_cosine,
            include_superseded=include_superseded,
        )

    def list_documents(
        self,
        *,
        scope: AccessScope,
        namespace: str | None = None,
        kind: str | None = None,
        tags: Sequence[str] = (),
        limit: int = 50,
        include_superseded: bool = False,
    ) -> list[DocumentMeta]:
        return run_list_documents(
            index=self._index,
            fresh_live_bytes=self._fresh_live_bytes,
            scope=scope,
            namespace=namespace,
            kind=kind,
            tags=tags,
            limit=limit,
            include_superseded=include_superseded,
        )

    def read_index(self, *, namespace: str, scope: AccessScope) -> str:
        ns = validate_namespace(namespace)
        if not scope.can_read_namespace(ns):
            raise AccessDeniedError(f"Read scope denies index for namespace {ns!r}.")
        content = self._store.read_namespace_index(ns)
        if content is None:
            raise DocumentNotFoundError(f"Namespace index not found: {ns}/INDEX.md")
        return content

    def record_usage(
        self,
        *,
        op: str,
        uris: Sequence[str],
        actor: str,
        scope: AccessScope,
        trace_id: str = "",
    ) -> int:
        clean_op = validate_usage_op(op)
        clean_actor = parse_actor_id(actor)
        clean_trace = validate_optional_id(trace_id, "trace_id")
        if isinstance(uris, (str, bytes)) or not uris:
            raise ValidationError("uris must be a non-empty sequence of memory:// URIs.")
        parsed_uris = [parse_memory_uri(u) for u in uris]
        for parsed in parsed_uris:
            if not scope.can_read(parsed):
                raise AccessDeniedError(f"Read scope denies {parsed.raw}")
        if self._usage_log is None:
            return 0
        now_iso = format_utc_iso(self._clock.now())
        for parsed in parsed_uris:
            self._usage_log.append(
                UsageEvent(
                    ts=now_iso,
                    op=clean_op,
                    uri=parsed.raw,
                    actor=clean_actor,
                    trace_id=clean_trace,
                )
            )
        return len(parsed_uris)

    def stats(self, *, scope: AccessScope, limit: int = 50) -> list[UsageStatsRow]:
        if isinstance(limit, bool) or limit < 1:
            raise ValidationError("Limit must be >= 1.")
        if not scope.read_scopes:
            raise AccessDeniedError("read_scopes is empty.")
        return self._index.query_usage_stats(scope=scope, limit=limit)

    def delete(self, *, uri: str, scope: AccessScope, expected_sha256: str | None = None) -> bool:
        parsed_uri = parse_memory_uri(uri)
        norm_expected = validate_sha256(expected_sha256) if expected_sha256 is not None else None
        if not scope.can_write(parsed_uri):
            raise AccessDeniedError(f"Write scope denies {parsed_uri.raw}")
        with self._store.write_lock():
            if norm_expected is not None:
                raw_bytes = self._store.read_raw_bytes(parsed_uri)
                if raw_bytes is None or _sha256_hex(raw_bytes) != norm_expected:
                    raise PreconditionFailedError(f"CAS sha256 mismatch on delete for {parsed_uri.raw}.")
            deleted = self._store.delete_document(parsed_uri)
            self._index.delete(parsed_uri.raw)
            return deleted

    def reindex(
        self,
        *,
        scope: AccessScope,
        check_only: bool = False,
        index_cap_lines: int = DEFAULT_INDEX_CAP_LINES,
        index_cap_bytes: int = DEFAULT_INDEX_CAP_BYTES,
    ) -> ReindexReport:
        return run_reindex(
            store=self._store,
            index=self._index,
            sanitizer=self._sanitizer,
            embedder=self._embedder,
            usage_log=self._usage_log,
            embed_single=self._embed_single,
            scope=scope,
            check_only=check_only,
            index_cap_lines=index_cap_lines,
            index_cap_bytes=index_cap_bytes,
        )
