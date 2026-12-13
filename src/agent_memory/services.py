"""Deterministic use-case orchestration for agent-memory (MemoryService)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace

from agent_memory.domain import (
    DEFAULT_MAX_DOCUMENT_BYTES,
    AccessDeniedError,
    AccessScope,
    ClaimCheckRef,
    DocumentMeta,
    DocumentNotFoundError,
    DocumentRecord,
    DocumentTooLargeError,
    EmbeddingStatus,
    IndexEntry,
    IntegrityError,
    MemoryUri,
    PreconditionFailedError,
    PutResult,
    ReindexReport,
    SearchHit,
    SearchMode,
    SearchResponse,
    SecretGateError,
    ValidationError,
    VerifyResult,
    format_utc_iso,
    normalize_vector,
    parse_actor_id,
    parse_memory_uri,
    rrf_fuse,
    validate_kind,
    validate_namespace,
    validate_optional_id,
    validate_sha256,
    validate_tag,
    validate_title,
)
from agent_memory.ports import (
    ClockPort,
    DocumentStorePort,
    EmbeddingPort,
    SanitizerPort,
    SearchIndexPort,
)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MemoryService:
    """Pure application service orchestrating Markdown vault, secret gate, and index."""

    def __init__(
        self,
        store: DocumentStorePort,
        index: SearchIndexPort,
        sanitizer: SanitizerPort,
        clock: ClockPort,
        *,
        embedder: EmbeddingPort | None = None,
        max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
    ) -> None:
        self._store = store
        self._index = index
        self._sanitizer = sanitizer
        self._clock = clock
        self._embedder = embedder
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
    ) -> PutResult:
        parsed_uri = parse_memory_uri(uri)
        clean_kind = validate_kind(kind)
        clean_title = validate_title(title)
        if not isinstance(body, str):
            raise ValidationError("Document body must be a string.")
        clean_author = parse_actor_id(author)
        clean_tags = [validate_tag(t) for t in tags]
        clean_trace = validate_optional_id(trace_id, "trace_id")
        clean_env = validate_optional_id(envelope_id, "envelope_id")
        clean_sources = tuple(sorted({parse_memory_uri(s).raw for s in source_uris}))

        norm_expected: str | None = None
        if expected_sha256 is not None:
            norm_expected = "" if expected_sha256 == "" else validate_sha256(expected_sha256)
        if not scope.can_write(parsed_uri):
            raise AccessDeniedError(f"Write scope denies {parsed_uri.raw}")

        total_redactions = 0
        all_rules: list[str] = []

        scrubbed_title, c, rules = self._scrub_text(clean_title, "title")
        total_redactions += c
        all_rules.extend(rules)

        scrubbed_tags_list: list[str] = []
        for tag in clean_tags:
            st, c, rules = self._scrub_text(tag, "tags")
            total_redactions += c
            all_rules.extend(rules)
            scrubbed_tags_list.append(validate_tag(st))
        scrubbed_tags = tuple(sorted(set(scrubbed_tags_list)))

        scrubbed_body, c, rules = self._scrub_text(body, "body")
        total_redactions += c
        all_rules.extend(rules)
        scrubbed_trace, c, rules = self._scrub_text(clean_trace, "trace_id")
        total_redactions += c
        all_rules.extend(rules)
        scrubbed_env, c, rules = self._scrub_text(clean_env, "envelope_id")
        total_redactions += c
        all_rules.extend(rules)

        embed_text = f"{scrubbed_title}\n{' '.join(scrubbed_tags)}\n{scrubbed_body}"
        embedding, embed_model, embed_status, embed_reason = self._embed_single(embed_text)

        with self._store.write_lock():
            existing = self._store.read_document(parsed_uri)
            if norm_expected == "" and existing is not None:
                raise PreconditionFailedError(f"Document already exists: {parsed_uri.raw}")
            if norm_expected not in (None, ""):
                if existing is None or _sha256_hex(existing[1]) != norm_expected:
                    raise PreconditionFailedError(f"CAS sha256 mismatch for {parsed_uri.raw}.")

            now_iso = format_utc_iso(self._clock.now())
            created_at = existing[0].meta.created_at if existing is not None else now_iso
            extra = existing[0].extra_frontmatter if existing is not None else ()
            for key, raw_block in extra:
                self._verify_clean(raw_block, f"frontmatter:{key}")
            if len(scrubbed_body.encode("utf-8")) > self._max_bytes:
                raise DocumentTooLargeError(f"Document body exceeds limit {self._max_bytes} bytes.")

            draft_meta = DocumentMeta(
                uri=parsed_uri.raw,
                kind=clean_kind,
                title=scrubbed_title,
                tags=scrubbed_tags,
                author=clean_author,
                created_at=created_at,
                updated_at=now_iso,
                trace_id=scrubbed_trace,
                envelope_id=scrubbed_env,
                source_uris=clean_sources,
            )
            draft_doc = DocumentRecord(meta=draft_meta, body=scrubbed_body, extra_frontmatter=extra)
            saved_meta, _ = self._store.write_document(draft_doc, create_only=(norm_expected == ""))
            saved_doc = DocumentRecord(meta=saved_meta, body=scrubbed_body, extra_frontmatter=extra)
            self._index.upsert(saved_doc, embedding=embedding, embedding_model=embed_model)

        return PutResult(
            claim_check=ClaimCheckRef(uri=saved_meta.uri, sha256=saved_meta.sha256),
            meta=saved_meta,
            created=(existing is None),
            redactions_applied=total_redactions,
            redacted_rules=tuple(dict.fromkeys(all_rules)),
            embedding_status=embed_status,
            embedding_reason=embed_reason,
        )

    def get(
        self,
        *,
        uri: str,
        scope: AccessScope,
        expected_sha256: str | None = None,
    ) -> DocumentRecord:
        parsed_uri = parse_memory_uri(uri)
        norm_expected = validate_sha256(expected_sha256) if expected_sha256 is not None else None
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
    ) -> SearchResponse:
        if not isinstance(query, str):
            raise ValidationError("Query must be a string.")
        if isinstance(limit, bool) or limit < 1:
            raise ValidationError("Limit must be >= 1.")
        clean_ns = validate_namespace(namespace) if namespace else None
        clean_kind = validate_kind(kind) if kind else None
        clean_tags = tuple(sorted({validate_tag(t) for t in tags}))
        if not scope.read_scopes:
            raise AccessDeniedError("read_scopes is empty.")

        pool_limit = max(limit * 4, 40)
        bm25_rows = self._index.search_bm25(
            query=query, scope=scope, limit=pool_limit, namespace=clean_ns, kind=clean_kind, tags=clean_tags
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

        if self._embedder is None:
            _, total_indexed = self._index.coverage(model="", dims=0)
            candidates = [(m.uri, sc, idx, None) for idx, (m, _, sc) in enumerate(bm25_rows, start=1)]
        else:
            q_vec, q_model, _, q_reason = self._embed_single(query)
            if q_vec is not None:
                vec_rows = self._index.search_vectors(
                    query_vector=q_vec,
                    model=q_model,
                    scope=scope,
                    limit=pool_limit,
                    namespace=clean_ns,
                    kind=clean_kind,
                    tags=clean_tags,
                )
                for meta, _ in vec_rows:
                    by_uri.setdefault(meta.uri, (meta, "", 0.0))
                candidates = rrf_fuse(bm25_uris, [m.uri for m, _ in vec_rows], k=60, limit=pool_limit)
                search_mode = "hybrid_rrf"
                vec_indexed, total_indexed = self._index.coverage(model=q_model, dims=len(q_vec))
            else:
                search_mode = "bm25_fallback"
                degraded = True
                degraded_reason = q_reason
                vec_indexed, total_indexed = self._index.coverage(model=self._embedder.model, dims=0)
                candidates = [(m.uri, sc, idx, None) for idx, (m, _, sc) in enumerate(bm25_rows, start=1)]

        hits: list[SearchHit] = []
        for cand_uri, score, r_bm25, r_vec in candidates:
            if len(hits) >= limit:
                break
            raw_bytes = self._fresh_live_bytes(cand_uri)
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

    def list_documents(
        self,
        *,
        scope: AccessScope,
        namespace: str | None = None,
        kind: str | None = None,
        tags: Sequence[str] = (),
        limit: int = 50,
    ) -> list[DocumentMeta]:
        if isinstance(limit, bool) or limit < 1:
            raise ValidationError("Limit must be >= 1.")
        clean_ns = validate_namespace(namespace) if namespace else None
        clean_kind = validate_kind(kind) if kind else None
        clean_tags = tuple(sorted({validate_tag(t) for t in tags}))
        if not scope.read_scopes:
            raise AccessDeniedError("read_scopes is empty.")

        rows = self._index.list_documents(
            scope=scope, namespace=clean_ns, kind=clean_kind, tags=clean_tags, limit=max(limit * 4, 40)
        )
        live: list[DocumentMeta] = []
        for meta in rows:
            if len(live) >= limit:
                break
            raw_bytes = self._fresh_live_bytes(meta.uri)
            if raw_bytes is None:
                continue
            live.append(replace(meta, sha256=_sha256_hex(raw_bytes), size_bytes=len(raw_bytes)))
        return live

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

    def reindex(self, *, scope: AccessScope) -> ReindexReport:
        if not scope.can_reindex():
            raise AccessDeniedError("Reindex requires 'memory://*' in both read and write scopes.")
        warnings: list[str] = []
        skipped = 0
        entries: list[IndexEntry] = []
        breaker_tripped = False
        embedding_status: EmbeddingStatus = "disabled" if self._embedder is None else "indexed"

        for item in self._store.iter_documents():
            if isinstance(item[0], str):
                skipped += 1
                warnings.append(str(item[1]))
                continue
            doc = item[0]
            assert isinstance(doc, DocumentRecord)
            if self._doc_has_secrets(doc, warnings):
                skipped += 1
                continue
            vec: tuple[float, ...] | None = None
            vec_model = ""
            if self._embedder is not None and not breaker_tripped:
                embed_text = f"{doc.meta.title}\n{' '.join(doc.meta.tags)}\n{doc.body}"
                vec, vec_model, status, reason = self._embed_single(embed_text)
                if status == "degraded":
                    breaker_tripped = True
                    embedding_status = "degraded"
                    warnings.append(f"Embedding circuit-breaker tripped ({reason}); continuing BM25-only.")
            entries.append(IndexEntry(doc=doc, embedding=vec, embedding_model=vec_model))

        with self._store.write_lock():
            self._index.replace_all(entries)
        return ReindexReport(
            indexed=len(entries),
            skipped=skipped,
            warnings=tuple(warnings),
            embedding_status=embedding_status,
        )

    def _doc_has_secrets(self, doc: DocumentRecord, warnings: list[str]) -> bool:
        parts = [doc.meta.title, " ".join(doc.meta.tags), doc.body]
        parts.extend(block for _, block in doc.extra_frontmatter)
        combined = "\n".join(parts)
        try:
            dirty = self._sanitizer.has_secrets(combined)
        except Exception as exc:
            warnings.append(f"Skipped {doc.meta.uri}: secret scanner failed ({type(exc).__name__}).")
            return True
        if not dirty:
            return False
        matcher = getattr(self._sanitizer, "matching_rules", None)
        rules = matcher(combined) if callable(matcher) else ("secret",)
        rule_text = ", ".join(rules) if rules else "secret"
        warnings.append(f"Skipped {doc.meta.uri}: detected unredacted secret(s) [{rule_text}].")
        return True
