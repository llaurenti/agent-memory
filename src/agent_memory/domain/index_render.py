"""Deterministic, capped per-namespace INDEX.md renderer (stdlib only, zero I/O)."""

from __future__ import annotations

from collections.abc import Sequence

from agent_memory.domain.models import (
    DEFAULT_INDEX_CAP_BYTES,
    DEFAULT_INDEX_CAP_LINES,
    DocumentMeta,
    ValidationError,
)
from agent_memory.domain.uri_acl import parse_memory_uri, validate_namespace


def _overflow_line(remaining: int) -> str:
    return f"<!-- OVERFLOW: {remaining} more active notes; use agent-memory search -->"


def _join_lines(lines: Sequence[str]) -> str:
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _fits(lines: Sequence[str], *, max_lines: int, max_bytes: int) -> bool:
    if len(lines) > max_lines:
        return False
    return len(_join_lines(lines).encode("utf-8")) <= max_bytes


def render_namespace_index(
    namespace: str,
    docs: Sequence[DocumentMeta],
    *,
    max_lines: int = DEFAULT_INDEX_CAP_LINES,
    max_bytes: int = DEFAULT_INDEX_CAP_BYTES,
) -> tuple[str, int]:
    """Render deterministic <namespace>/INDEX.md for active docs, capped by lines and UTF-8 bytes.

    Returns (content, overflow_count). When truncated, appends the canonical overflow HTML comment.
    """
    ns = validate_namespace(namespace)
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ValidationError(f"max_lines must be an integer >= 1, got {max_lines!r}.")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValidationError(f"max_bytes must be an integer >= 1, got {max_bytes!r}.")

    prefix = f"memory://{ns}/"
    active_by_slug: list[tuple[str, DocumentMeta]] = []
    for doc in docs:
        if doc.status != "active":
            continue
        parsed = parse_memory_uri(doc.uri)
        if parsed.namespace != ns:
            continue
        slug = parsed.raw[len(prefix) :]
        active_by_slug.append((slug, doc))
    active_by_slug.sort(key=lambda pair: pair[0])

    entry_lines: list[str] = []
    for slug, doc in active_by_slug:
        pin_marker = " [pinned]" if doc.pinned else ""
        tags_marker = f" ({', '.join(doc.tags)})" if doc.tags else ""
        entry_lines.append(f"- [{slug}]({slug}.md){pin_marker} — {doc.title}{tags_marker}")

    base_lines: list[str] = [f"# {ns} Index", ""]
    if not _fits(base_lines, max_lines=max_lines, max_bytes=max_bytes):
        base_lines = [f"# {ns} Index"]
        if not _fits(base_lines, max_lines=max_lines, max_bytes=max_bytes):
            base_lines = []

    total = len(entry_lines)
    if total == 0:
        empty_candidate = base_lines + ["_No active notes._"]
        if _fits(empty_candidate, max_lines=max_lines, max_bytes=max_bytes):
            return (_join_lines(empty_candidate), 0)
        return (_join_lines(base_lines), 0)

    if _fits(base_lines + entry_lines, max_lines=max_lines, max_bytes=max_bytes):
        return (_join_lines(base_lines + entry_lines), 0)

    included: list[str] = []
    for idx, entry in enumerate(entry_lines):
        remaining = total - (idx + 1)
        if remaining == 0:
            candidate = base_lines + included + [entry]
        else:
            candidate = base_lines + included + [entry, _overflow_line(remaining)]
        if _fits(candidate, max_lines=max_lines, max_bytes=max_bytes):
            included.append(entry)
        else:
            break

    overflow_count = total - len(included)
    final_lines = list(base_lines) + included
    if overflow_count > 0:
        marker = _overflow_line(overflow_count)
        if _fits(final_lines + [marker], max_lines=max_lines, max_bytes=max_bytes):
            final_lines.append(marker)
        elif _fits([marker], max_lines=max_lines, max_bytes=max_bytes):
            final_lines = [marker]

    return (_join_lines(final_lines), overflow_count)
