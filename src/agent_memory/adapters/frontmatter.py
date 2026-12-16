"""Pure-stdlib YAML frontmatter subset parser and canonical LF Markdown serializer."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_memory.domain import (
    EPOCH_SENTINEL_UTC,
    SCHEMA_VERSION,
    DocumentMeta,
    DocumentRecord,
    MemoryUri,
    ValidationError,
    format_utc_iso,
    parse_actor_id,
    parse_memory_uri,
    validate_code_ref,
    validate_kind,
    validate_optional_id,
    validate_status,
    validate_tag,
    validate_title,
)

_CANONICAL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "uri",
        "kind",
        "title",
        "tags",
        "author",
        "created_at",
        "updated_at",
        "trace_id",
        "envelope_id",
        "source_uris",
        "pinned",
        "status",
        "supersedes",
        "superseded_by",
        "code_refs",
    }
)
_KEY_LINE_RE = re.compile(r"\A([A-Za-z_][A-Za-z0-9_.-]*):(?:\s*(.*))?\Z")
_INT_RE = re.compile(r"\A-?[0-9]+\Z")
_H1_RE = re.compile(r"(?m)^# +(.+)$")
_UNQUOTED_BAD_START = ("&", "*", "{", "[", "!", "@", "`", "|", ">")


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if val.startswith('"'):
        if len(val) < 2 or not val.endswith('"'):
            raise ValidationError("Unterminated double-quoted YAML scalar.")
        try:
            parsed = json.loads(val)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"Invalid double-quoted YAML string: {exc.msg}") from exc
        if not isinstance(parsed, str):
            raise ValidationError("Invalid double-quoted YAML scalar.")
        return parsed
    if val.startswith("'"):
        if len(val) < 2 or not val.endswith("'"):
            raise ValidationError("Unterminated single-quoted YAML scalar.")
        inner = val[1:-1]
        # Verify single quotes inside are doubled ('')
        idx = 0
        out: list[str] = []
        while idx < len(inner):
            ch = inner[idx]
            if ch == "'":
                if idx + 1 >= len(inner) or inner[idx + 1] != "'":
                    raise ValidationError("Invalid unescaped single quote inside YAML scalar.")
                out.append("'")
                idx += 2
            else:
                out.append(ch)
                idx += 1
        return "".join(out)
    if val[0] in _UNQUOTED_BAD_START:
        raise ValidationError(f"Unsupported YAML construct starting with {val[0]!r}.")
    if ": " in val:
        raise ValidationError("Unsupported inline YAML mapping or unquoted colon-space.")
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.fullmatch(val):
        return int(val)
    return val


def _parse_flow_list(raw: str) -> list[Any]:
    text = raw.strip()
    if not text.startswith("[") or not text.endswith("]"):
        raise ValidationError("Malformed inline YAML flow list.")
    inner = text[1:-1].strip()
    if not inner:
        return []
    items: list[Any] = []
    cur: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in inner:
        if quote == '"':
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
            continue
        if quote == "'":
            cur.append(ch)
            if ch == "'":
                quote = None
            continue
        if ch in {'"', "'"}:
            quote = ch
            cur.append(ch)
        elif ch in {"[", "{", "&", "*"}:
            raise ValidationError("Unsupported nested or anchor YAML construct inside flow list.")
        elif ch == ",":
            token = "".join(cur).strip()
            if not token:
                raise ValidationError("Empty element in YAML flow list.")
            items.append(_parse_scalar(token))
            cur = []
        else:
            cur.append(ch)
    if quote is not None:
        raise ValidationError("Unterminated quoted string in YAML flow list.")
    last = "".join(cur).strip()
    if not last:
        raise ValidationError("Trailing comma in YAML flow list.")
    items.append(_parse_scalar(last))
    return items


def _parse_frontmatter_lines(fm_lines: list[str]) -> tuple[dict[str, Any], tuple[tuple[str, str], ...]]:
    parsed: dict[str, Any] = {}
    extra_blocks: dict[str, str] = {}
    idx = 0
    total = len(fm_lines)
    while idx < total:
        line = fm_lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if line[0].isspace():
            raise ValidationError("Unsupported nested YAML or unexpected indentation.")
        match = _KEY_LINE_RE.fullmatch(line)
        if not match:
            raise ValidationError(f"Malformed YAML frontmatter line {idx + 1}.")
        key = match.group(1)
        if key in parsed:
            raise ValidationError(f"Duplicate frontmatter key: {key!r}.")
        rest = (match.group(2) or "").strip()
        start_idx = idx
        idx += 1

        if not rest:
            items: list[Any] = []
            block_lines = [line]
            while idx < total:
                sub = fm_lines[idx]
                sub_stripped = sub.strip()
                if not sub_stripped or sub_stripped.startswith("#"):
                    idx += 1
                    continue
                if re.match(r"^\s*-\s+", sub):
                    item_raw = re.sub(r"^\s*-\s+", "", sub, count=1)
                    items.append(_parse_scalar(item_raw))
                    block_lines.append(sub)
                    idx += 1
                    continue
                if sub[0].isspace():
                    raise ValidationError(f"Unsupported nested YAML under key {key!r}.")
                break
            parsed[key] = items
            if key not in _CANONICAL_KEYS:
                extra_blocks[key] = "\n".join(block_lines)
            continue

        if rest.startswith("["):
            parsed[key] = _parse_flow_list(rest)
        else:
            parsed[key] = _parse_scalar(rest)
        if key not in _CANONICAL_KEYS:
            extra_blocks[key] = line

    return parsed, tuple(sorted(extra_blocks.items()))


def _normalize_timestamp(raw: Any, field_name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError(f"Frontmatter {field_name} must be a non-empty ISO-8601 string.")
    text = raw.strip()
    if text.endswith("Z"):
        iso_in = text[:-1] + "+00:00"
    else:
        iso_in = text
    try:
        dt = datetime.fromisoformat(iso_in)
    except ValueError as exc:
        raise ValidationError(f"Invalid ISO-8601 timestamp in {field_name}: {raw!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return format_utc_iso(dt)


def _format_scalar(value: str) -> str:
    if not value:
        return '""'
    if (
        value[0] in _UNQUOTED_BAD_START
        or value[0] in {"'", '"', "-", "?"}
        or any(ch in value for ch in (": ", " #", "\n", "\r", "\t", "\x00"))
        or value.lower() in {"true", "false", "null", "~"}
        or _INT_RE.fullmatch(value)
        or value != value.strip()
    ):
        return json.dumps(value, ensure_ascii=False)
    return value


def parse_markdown_document(raw_bytes: bytes, uri: MemoryUri) -> DocumentRecord:
    """Parse UTF-8 Markdown + optional YAML frontmatter into a validated DocumentRecord."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"Document {uri.raw} is not valid UTF-8.") from exc
    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n")

    lines = text.split("\n")
    fm_data: dict[str, Any] = {}
    extra: tuple[tuple[str, str], ...] = ()
    body = text
    if lines and lines[0] == "---":
        close_idx: int | None = None
        for idx in range(1, len(lines)):
            if lines[idx] == "---":
                close_idx = idx
                break
        if close_idx is None:
            raise ValidationError("Frontmatter opening '---' is missing closing '---'.")
        fm_data, extra = _parse_frontmatter_lines(lines[1:close_idx])
        raw_body = "\n".join(lines[close_idx + 1 :])
        body = raw_body[1:] if raw_body.startswith("\n") else raw_body

    if "schema_version" in fm_data:
        sv = fm_data["schema_version"]
        if isinstance(sv, bool) or sv != SCHEMA_VERSION:
            raise ValidationError(f"Unsupported schema_version: {sv!r}.")

    if "uri" in fm_data:
        fm_uri = fm_data["uri"]
        if not isinstance(fm_uri, str) or parse_memory_uri(fm_uri).raw != uri.raw:
            raise ValidationError(f"Frontmatter URI {fm_uri!r} does not match path {uri.raw!r}.")

    kind = validate_kind(str(fm_data["kind"])) if "kind" in fm_data else "note"

    raw_title = fm_data.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        title = validate_title(raw_title)
    elif "title" in fm_data and raw_title not in (None, ""):
        raise ValidationError("Frontmatter title must be a non-empty string.")
    else:
        h1 = _H1_RE.search(body)
        title = validate_title(h1.group(1)) if h1 else Path(uri.rel_path).stem

    if "tags" in fm_data:
        raw_tags = fm_data["tags"]
        if not isinstance(raw_tags, list):
            raise ValidationError("Frontmatter tags must be a list.")
        tags = tuple(sorted({validate_tag(str(t)) for t in raw_tags}))
    else:
        tags = ()

    raw_author = fm_data.get("author")
    if isinstance(raw_author, str) and raw_author.strip():
        author = parse_actor_id(raw_author)
    elif "author" in fm_data and raw_author not in (None, ""):
        raise ValidationError("Frontmatter author must be a valid actor ID.")
    else:
        author = "human:vault"

    has_c = "created_at" in fm_data and fm_data["created_at"] not in (None, "")
    has_u = "updated_at" in fm_data and fm_data["updated_at"] not in (None, "")
    if has_c and has_u:
        created_at = _normalize_timestamp(fm_data["created_at"], "created_at")
        updated_at = _normalize_timestamp(fm_data["updated_at"], "updated_at")
    elif has_c:
        created_at = _normalize_timestamp(fm_data["created_at"], "created_at")
        updated_at = created_at
    elif has_u:
        updated_at = _normalize_timestamp(fm_data["updated_at"], "updated_at")
        created_at = updated_at
    else:
        created_at = EPOCH_SENTINEL_UTC
        updated_at = EPOCH_SENTINEL_UTC

    trace_id = validate_optional_id(str(fm_data.get("trace_id") or ""), "trace_id")
    envelope_id = validate_optional_id(str(fm_data.get("envelope_id") or ""), "envelope_id")
    if "source_uris" in fm_data:
        raw_sources = fm_data["source_uris"]
        if not isinstance(raw_sources, list):
            raise ValidationError("Frontmatter source_uris must be a list.")
        source_uris = tuple(sorted({parse_memory_uri(str(s)).raw for s in raw_sources}))
    else:
        source_uris = ()

    if "pinned" in fm_data:
        raw_pinned = fm_data["pinned"]
        if not isinstance(raw_pinned, bool):
            raise ValidationError(f"Frontmatter pinned must be a boolean, got {raw_pinned!r}.")
        pinned = raw_pinned
    else:
        pinned = False

    if "status" in fm_data:
        raw_status = fm_data["status"]
        if not isinstance(raw_status, str):
            raise ValidationError(f"Frontmatter status must be a string, got {raw_status!r}.")
        status = validate_status(raw_status)
    else:
        status = "active"

    if "supersedes" in fm_data:
        raw_supersedes = fm_data["supersedes"]
        if not isinstance(raw_supersedes, list):
            raise ValidationError("Frontmatter supersedes must be a list.")
        supersedes = tuple(sorted({parse_memory_uri(s).raw for s in raw_supersedes}))
    else:
        supersedes = ()

    if "superseded_by" in fm_data and fm_data["superseded_by"] not in (None, ""):
        raw_superseded_by = fm_data["superseded_by"]
        if not isinstance(raw_superseded_by, str):
            raise ValidationError("Frontmatter superseded_by must be a memory:// URI string.")
        superseded_by = parse_memory_uri(raw_superseded_by).raw
        if status == "active":
            raise ValidationError("Frontmatter superseded_by is forbidden when status is 'active'.")
    else:
        superseded_by = ""

    if "code_refs" in fm_data:
        raw_code_refs = fm_data["code_refs"]
        if not isinstance(raw_code_refs, list):
            raise ValidationError("Frontmatter code_refs must be a list.")
        code_refs = tuple(sorted({validate_code_ref(c) for c in raw_code_refs}))
    else:
        code_refs = ()

    digest = hashlib.sha256(raw_bytes).hexdigest()
    meta = DocumentMeta(
        uri=uri.raw,
        kind=kind,
        title=title,
        tags=tags,
        author=author,
        created_at=created_at,
        updated_at=updated_at,
        trace_id=trace_id,
        envelope_id=envelope_id,
        source_uris=source_uris,
        sha256=digest,
        size_bytes=len(raw_bytes),
        schema_version=SCHEMA_VERSION,
        pinned=pinned,
        status=status,
        supersedes=supersedes,
        superseded_by=superseded_by,
        code_refs=code_refs,
    )
    return DocumentRecord(meta=meta, body=body, extra_frontmatter=extra)


def serialize_markdown_document(doc: DocumentRecord) -> bytes:
    """Serialize DocumentRecord into canonical LF UTF-8 Markdown without BOM or sha256."""
    meta = doc.meta
    status = validate_status(meta.status)
    superseded_by = ""
    if meta.superseded_by:
        if status == "active":
            raise ValidationError("superseded_by is forbidden when status is 'active'.")
        superseded_by = parse_memory_uri(meta.superseded_by).raw

    lines: list[str] = [
        "---",
        f"schema_version: {SCHEMA_VERSION}",
        f"uri: {meta.uri}",
        f"kind: {meta.kind}",
        f"title: {json.dumps(meta.title, ensure_ascii=False)}",
    ]
    if meta.tags:
        lines.append("tags:")
        for tag in sorted(set(meta.tags)):
            lines.append(f"  - {_format_scalar(tag)}")
    else:
        lines.append("tags: []")
    lines.extend(
        [
            f"author: {meta.author}",
            f"created_at: {meta.created_at}",
            f"updated_at: {meta.updated_at}",
        ]
    )
    if meta.trace_id:
        lines.append(f"trace_id: {_format_scalar(meta.trace_id)}")
    if meta.envelope_id:
        lines.append(f"envelope_id: {_format_scalar(meta.envelope_id)}")
    if meta.source_uris:
        lines.append("source_uris:")
        for src in sorted(set(meta.source_uris)):
            lines.append(f"  - {src}")
    lines.append(f"pinned: {'true' if meta.pinned else 'false'}")
    lines.append(f"status: {status}")
    if meta.supersedes:
        lines.append("supersedes:")
        for sup in sorted({parse_memory_uri(s).raw for s in meta.supersedes}):
            lines.append(f"  - {sup}")
    else:
        lines.append("supersedes: []")
    if status == "superseded" and superseded_by:
        lines.append(f"superseded_by: {superseded_by}")
    if meta.code_refs:
        lines.append("code_refs:")
        for ref in sorted({validate_code_ref(c) for c in meta.code_refs}):
            lines.append(f"  - {_format_scalar(ref)}")
    else:
        lines.append("code_refs: []")
    for _, raw_block in sorted(doc.extra_frontmatter, key=lambda pair: pair[0]):
        lines.append(raw_block)
    lines.append("---")
    lines.append("")
    normalized_body = doc.body.replace("\r\n", "\n")
    payload = "\n".join(lines) + "\n" + normalized_body
    return payload.encode("utf-8")
