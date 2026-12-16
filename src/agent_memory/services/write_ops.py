"""Write/mutation use-case helpers for MemoryService (validation, secret-scrub, CAS put)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence

from agent_memory.domain import (
    AccessDeniedError,
    AccessScope,
    ClaimCheckRef,
    DocumentMeta,
    DocumentRecord,
    DocumentTooLargeError,
    EmbeddingStatus,
    PreconditionFailedError,
    PutResult,
    ValidationError,
    format_utc_iso,
    parse_actor_id,
    parse_memory_uri,
    validate_code_ref,
    validate_kind,
    validate_optional_id,
    validate_sha256,
    validate_status,
    validate_tag,
    validate_title,
)
from agent_memory.ports import ClockPort, DocumentStorePort, SearchIndexPort

ScrubFn = Callable[[str, str], tuple[str, int, tuple[str, ...]]]
VerifyCleanFn = Callable[[str, str], None]
EmbedSingleFn = Callable[[str], tuple[tuple[float, ...] | None, str, EmbeddingStatus, str]]


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_put(
    *,
    store: DocumentStorePort,
    index: SearchIndexPort,
    clock: ClockPort,
    max_bytes: int,
    scrub_text: ScrubFn,
    verify_clean: VerifyCleanFn,
    embed_single: EmbedSingleFn,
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
    parsed_uri = parse_memory_uri(uri)
    clean_kind = validate_kind(kind)
    clean_title = validate_title(title)
    if not isinstance(body, str):
        raise ValidationError("Document body must be a string.")
    if not isinstance(pinned, bool):
        raise ValidationError("pinned must be a boolean.")
    clean_status = validate_status(status)
    clean_author = parse_actor_id(author)
    clean_tags = [validate_tag(t) for t in tags]
    clean_trace = validate_optional_id(trace_id, "trace_id")
    clean_env = validate_optional_id(envelope_id, "envelope_id")
    clean_sources = tuple(sorted({parse_memory_uri(s).raw for s in source_uris}))
    clean_supersedes = tuple(sorted({parse_memory_uri(s).raw for s in supersedes}))
    clean_superseded_by = ""
    if superseded_by:
        if clean_status != "superseded":
            raise ValidationError("superseded_by is only allowed when status is 'superseded'.")
        clean_superseded_by = parse_memory_uri(superseded_by).raw
    clean_code_refs = [validate_code_ref(c) for c in code_refs]

    norm_expected: str | None = None
    if expected_sha256 is not None:
        norm_expected = "" if expected_sha256 == "" else validate_sha256(expected_sha256)
    if not scope.can_write(parsed_uri):
        raise AccessDeniedError(f"Write scope denies {parsed_uri.raw}")

    total_redactions = 0
    all_rules: list[str] = []

    scrubbed_title, c, rules = scrub_text(clean_title, "title")
    total_redactions += c
    all_rules.extend(rules)

    scrubbed_tags_list: list[str] = []
    for tag in clean_tags:
        st, c, rules = scrub_text(tag, "tags")
        total_redactions += c
        all_rules.extend(rules)
        scrubbed_tags_list.append(validate_tag(st))
    scrubbed_tags = tuple(sorted(set(scrubbed_tags_list)))

    scrubbed_refs_list: list[str] = []
    for ref in clean_code_refs:
        sr, c, rules = scrub_text(ref, "code_refs")
        total_redactions += c
        all_rules.extend(rules)
        scrubbed_refs_list.append(validate_code_ref(sr))
    scrubbed_code_refs = tuple(sorted(set(scrubbed_refs_list)))

    scrubbed_body, c, rules = scrub_text(body, "body")
    total_redactions += c
    all_rules.extend(rules)
    scrubbed_trace, c, rules = scrub_text(clean_trace, "trace_id")
    total_redactions += c
    all_rules.extend(rules)
    scrubbed_env, c, rules = scrub_text(clean_env, "envelope_id")
    total_redactions += c
    all_rules.extend(rules)

    embed_text = f"{scrubbed_title}\n{' '.join(scrubbed_tags)}\n{scrubbed_body}"
    embedding, embed_model, embed_status, embed_reason = embed_single(embed_text)

    with store.write_lock():
        existing = store.read_document(parsed_uri)
        if norm_expected == "" and existing is not None:
            raise PreconditionFailedError(f"Document already exists: {parsed_uri.raw}")
        if norm_expected not in (None, ""):
            if existing is None or _sha256_hex(existing[1]) != norm_expected:
                raise PreconditionFailedError(f"CAS sha256 mismatch for {parsed_uri.raw}.")

        now_iso = format_utc_iso(clock.now())
        created_at = existing[0].meta.created_at if existing is not None else now_iso
        extra = existing[0].extra_frontmatter if existing is not None else ()
        for key, raw_block in extra:
            verify_clean(raw_block, f"frontmatter:{key}")
        if len(scrubbed_body.encode("utf-8")) > max_bytes:
            raise DocumentTooLargeError(f"Document body exceeds limit {max_bytes} bytes.")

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
            pinned=pinned,
            status=clean_status,
            supersedes=clean_supersedes,
            superseded_by=clean_superseded_by,
            code_refs=scrubbed_code_refs,
        )
        draft_doc = DocumentRecord(meta=draft_meta, body=scrubbed_body, extra_frontmatter=extra)
        saved_meta, _ = store.write_document(draft_doc, create_only=(norm_expected == ""))
        saved_doc = DocumentRecord(meta=saved_meta, body=scrubbed_body, extra_frontmatter=extra)
        index.upsert(saved_doc, embedding=embedding, embedding_model=embed_model)

    return PutResult(
        claim_check=ClaimCheckRef(uri=saved_meta.uri, sha256=saved_meta.sha256),
        meta=saved_meta,
        created=(existing is None),
        redactions_applied=total_redactions,
        redacted_rules=tuple(dict.fromkeys(all_rules)),
        embedding_status=embed_status,
        embedding_reason=embed_reason,
    )
