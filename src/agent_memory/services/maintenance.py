"""Reindex, check-only validation, INDEX.md generation, and usage projection helpers."""

from __future__ import annotations

from collections.abc import Callable

from agent_memory.domain import (
    DEFAULT_INDEX_CAP_BYTES,
    DEFAULT_INDEX_CAP_LINES,
    AccessDeniedError,
    AccessScope,
    DocumentMeta,
    DocumentRecord,
    EmbeddingStatus,
    IndexEntry,
    ReindexReport,
    UsageStatsRow,
    ValidationError,
    parse_memory_uri,
    render_namespace_index,
    validate_code_ref,
)
from agent_memory.ports import (
    DocumentStorePort,
    EmbeddingPort,
    SanitizerPort,
    SearchIndexPort,
    UsageLogPort,
)

EmbedSingleFn = Callable[[str], tuple[tuple[float, ...] | None, str, EmbeddingStatus, str]]


def _doc_has_secrets(sanitizer: SanitizerPort, doc: DocumentRecord, warnings: list[str]) -> bool:
    parts = [doc.meta.title, " ".join(doc.meta.tags), " ".join(doc.meta.code_refs), doc.body]
    parts.extend(block for _, block in doc.extra_frontmatter)
    combined = "\n".join(parts)
    try:
        dirty = sanitizer.has_secrets(combined)
    except Exception as exc:
        warnings.append(f"Skipped {doc.meta.uri}: secret scanner failed ({type(exc).__name__}).")
        return True
    if not dirty:
        return False
    matcher = getattr(sanitizer, "matching_rules", None)
    rules = matcher(combined) if callable(matcher) else ("secret",)
    rule_text = ", ".join(rules) if rules else "secret"
    warnings.append(f"Skipped {doc.meta.uri}: detected unredacted secret(s) [{rule_text}].")
    return True


def _validate_doc_code_refs(doc: DocumentRecord, warnings: list[str]) -> bool:
    for ref in doc.meta.code_refs:
        try:
            validate_code_ref(ref)
        except ValidationError as exc:
            warnings.append(f"Skipped {doc.meta.uri}: invalid code_ref ({exc}).")
            return False
    return True


def run_reindex(
    *,
    store: DocumentStorePort,
    index: SearchIndexPort,
    sanitizer: SanitizerPort,
    embedder: EmbeddingPort | None,
    usage_log: UsageLogPort | None,
    embed_single: EmbedSingleFn,
    scope: AccessScope,
    check_only: bool = False,
    index_cap_lines: int = DEFAULT_INDEX_CAP_LINES,
    index_cap_bytes: int = DEFAULT_INDEX_CAP_BYTES,
) -> ReindexReport:
    if not scope.can_reindex():
        raise AccessDeniedError("Reindex requires 'memory://*' in both read and write scopes.")
    if not isinstance(check_only, bool):
        raise ValidationError("check_only must be a boolean.")
    if isinstance(index_cap_lines, bool) or not isinstance(index_cap_lines, int) or index_cap_lines < 1:
        raise ValidationError(f"index_cap_lines must be an integer >= 1, got {index_cap_lines!r}.")
    if isinstance(index_cap_bytes, bool) or not isinstance(index_cap_bytes, int) or index_cap_bytes < 1:
        raise ValidationError(f"index_cap_bytes must be an integer >= 1, got {index_cap_bytes!r}.")

    warnings: list[str] = []
    skipped = 0
    entries: list[IndexEntry] = []
    by_namespace: dict[str, list[DocumentMeta]] = {}
    breaker_tripped = False
    embedding_status: EmbeddingStatus = "disabled" if embedder is None else "indexed"

    for item in store.iter_documents():
        if isinstance(item[0], str):
            skipped += 1
            warnings.append(str(item[1]))
            continue
        doc = item[0]
        assert isinstance(doc, DocumentRecord)
        if not _validate_doc_code_refs(doc, warnings):
            skipped += 1
            continue
        if _doc_has_secrets(sanitizer, doc, warnings):
            skipped += 1
            continue

        ns = parse_memory_uri(doc.meta.uri).namespace
        by_namespace.setdefault(ns, []).append(doc.meta)

        vec: tuple[float, ...] | None = None
        vec_model = ""
        if not check_only and embedder is not None and not breaker_tripped:
            embed_text = f"{doc.meta.title}\n{' '.join(doc.meta.tags)}\n{doc.body}"
            vec, vec_model, status, reason = embed_single(embed_text)
            if status == "degraded":
                breaker_tripped = True
                embedding_status = "degraded"
                warnings.append(f"Embedding circuit-breaker tripped ({reason}); continuing BM25-only.")
        entries.append(IndexEntry(doc=doc, embedding=vec, embedding_model=vec_model))

    if check_only:
        return ReindexReport(
            indexed=len(entries),
            skipped=skipped,
            warnings=tuple(warnings),
            embedding_status=embedding_status,
            checked_only=True,
            indexes_written=(),
            usage_events_projected=0,
        )

    rendered_indexes: list[tuple[str, str]] = []
    for ns in sorted(by_namespace.keys()):
        content, _ = render_namespace_index(
            ns,
            by_namespace[ns],
            max_lines=index_cap_lines,
            max_bytes=index_cap_bytes,
        )
        rendered_indexes.append((ns, content))

    usage_rows: list[UsageStatsRow] = []
    usage_events_projected = 0
    if usage_log is not None:
        usage_rows = usage_log.aggregate()
        usage_events_projected = sum(
            r.inject_count + r.fetch_count + r.cite_count for r in usage_rows
        )

    indexes_written: list[str] = []
    with store.write_lock():
        index.replace_all(entries)
        if usage_log is not None:
            index.replace_usage_stats(usage_rows)
        for ns, content in rendered_indexes:
            store.write_namespace_index(ns, content)
            indexes_written.append(f"{ns}/INDEX.md")

    return ReindexReport(
        indexed=len(entries),
        skipped=skipped,
        warnings=tuple(warnings),
        embedding_status=embedding_status,
        checked_only=False,
        indexes_written=tuple(indexes_written),
        usage_events_projected=usage_events_projected,
    )
