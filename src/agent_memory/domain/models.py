"""Pure domain models, typed errors, and scalar validators (stdlib only, zero I/O)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

SCHEMA_VERSION = 1
DEFAULT_MAX_DOCUMENT_BYTES = 1_048_576
EPOCH_SENTINEL_UTC = "1970-01-01T00:00:00Z"

DocumentKind = Literal["note", "session", "decision", "artifact"]
EmbeddingStatus = Literal["disabled", "indexed", "degraded"]
SearchMode = Literal["bm25", "hybrid_rrf", "bm25_fallback"]

VALID_KINDS: frozenset[str] = frozenset({"note", "session", "decision", "artifact"})


class AgentMemoryError(Exception):
    """Base error for all agent-memory domain and adapter failures."""


class ValidationError(AgentMemoryError):
    """Raised on malformed URI, actor, kind, tag, scope, sha256, symlink, or YAML."""


class DocumentTooLargeError(AgentMemoryError):
    """Raised when a document exceeds max_document_bytes."""


class AccessDeniedError(AgentMemoryError):
    """Raised fail-closed when read_scopes / write_scopes / reindex ACLs deny access."""


class DocumentNotFoundError(AgentMemoryError):
    """Raised when a canonical URI does not exist (only after ACL check passes)."""


class IntegrityError(AgentMemoryError):
    """Raised when on-disk Claim-Check SHA-256 fails verification."""


class PreconditionFailedError(AgentMemoryError):
    """Raised on atomic create-only collision or CAS expected_sha256 mismatch."""


class SecretGateError(AgentMemoryError):
    """Raised fail-closed when SanitizerPort fails or leaves secret residue."""


class StorageError(AgentMemoryError):
    """Raised on unexpected filesystem, lock, or SQLite I/O failure."""


@dataclass(frozen=True)
class MemoryUri:
    """Parsed canonical memory://<namespace>/<subpath> URI."""

    raw: str
    namespace: str
    rel_path: str


@dataclass(frozen=True)
class ClaimCheckRef:
    """Canonical Claim-Check reference for agent-bus Envelope.context_uris."""

    uri: str
    sha256: str

    def as_fragment(self) -> str:
        """Return URI#sha256=HEX representation."""
        return f"{self.uri}#sha256={self.sha256}"


@dataclass(frozen=True)
class DocumentMeta:
    """Canonical metadata for a stored Markdown document."""

    uri: str
    kind: DocumentKind
    title: str
    tags: tuple[str, ...]
    author: str
    created_at: str
    updated_at: str
    trace_id: str = ""
    envelope_id: str = ""
    source_uris: tuple[str, ...] = ()
    sha256: str = ""
    size_bytes: int = 0
    schema_version: int = SCHEMA_VERSION


@dataclass(frozen=True)
class DocumentRecord:
    """Full Markdown document including body and preserved unknown frontmatter blocks."""

    meta: DocumentMeta
    body: str
    extra_frontmatter: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class IndexEntry:
    """Prepared record + optional unit-normalized embedding for atomic reindex swap."""

    doc: DocumentRecord
    embedding: tuple[float, ...] | None = None
    embedding_model: str = ""


@dataclass(frozen=True)
class ScrubResult:
    """Output of SanitizerPort.scrub()."""

    text: str
    redaction_count: int
    rules_triggered: tuple[str, ...]


@dataclass(frozen=True)
class PutResult:
    """Result of MemoryService.put()."""

    claim_check: ClaimCheckRef
    meta: DocumentMeta
    created: bool
    redactions_applied: int
    redacted_rules: tuple[str, ...]
    embedding_status: EmbeddingStatus
    embedding_reason: str = ""


@dataclass(frozen=True)
class VerifyResult:
    """Result of MemoryService.verify()."""

    uri: str
    expected_sha256: str
    actual_sha256: str
    ok: bool
    size_bytes: int


@dataclass(frozen=True)
class SearchHit:
    """Ranked search result with on-disk Claim-Check metadata."""

    claim_check: ClaimCheckRef
    kind: str
    title: str
    tags: tuple[str, ...]
    author: str
    updated_at: str
    snippet: str
    score: float
    bm25_rank: int | None
    vector_rank: int | None


@dataclass(frozen=True)
class SearchResponse:
    """Result of MemoryService.search()."""

    query: str
    hits: tuple[SearchHit, ...]
    search_mode: SearchMode
    degraded: bool
    degraded_reason: str = ""
    vector_indexed_count: int = 0
    total_indexed_count: int = 0


@dataclass(frozen=True)
class ReindexReport:
    """Summary of MemoryService.reindex()."""

    indexed: int
    skipped: int
    warnings: tuple[str, ...]
    embedding_status: EmbeddingStatus


def format_utc_iso(dt: datetime) -> str:
    """Format an injected datetime as UTC RFC 3339 string ending in 'Z'."""
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.isoformat(timespec="seconds").replace("+00:00", "Z")


def validate_kind(raw: str) -> DocumentKind:
    """Validate allowed document kind."""
    if not isinstance(raw, str):
        raise ValidationError(f"Document kind must be a string, got {type(raw).__name__}.")
    cleaned = raw.strip()
    if cleaned not in VALID_KINDS:
        allowed = ", ".join(sorted(VALID_KINDS))
        raise ValidationError(f"Invalid kind {raw!r}: expected one of {allowed}.")
    return cleaned  # type: ignore[return-value]


def validate_title(raw: str) -> str:
    """Validate non-empty single-line title."""
    if not isinstance(raw, str):
        raise ValidationError("Title must be a string.")
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValidationError("Title must not contain NUL or newline characters.")
    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError("Title must not be empty.")
    if len(cleaned) > 512:
        raise ValidationError("Title exceeds 512 characters.")
    return cleaned


def validate_tag(raw: str) -> str:
    """Validate a single document tag."""
    if not isinstance(raw, str):
        raise ValidationError("Tag must be a string.")
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValidationError("Tag must not contain NUL or newline characters.")
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 64:
        raise ValidationError(f"Invalid tag {raw!r}: must be 1..64 characters.")
    return cleaned


def validate_optional_id(raw: str, field_name: str) -> str:
    """Validate optional correlation identifier (trace_id / envelope_id)."""
    if not isinstance(raw, str):
        raise ValidationError(f"{field_name} must be a string.")
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned) or len(cleaned) > 128:
        raise ValidationError(f"Invalid {field_name} {raw!r}: invalid characters or length > 128.")
    return cleaned
