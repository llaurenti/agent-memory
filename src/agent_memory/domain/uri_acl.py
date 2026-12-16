"""Pure URI, actor, SHA-256, and role-scope ACL validators (stdlib only)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent_memory.domain.models import MemoryUri, ValidationError

MAX_URI_LENGTH = 256
_SEGMENT_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z")
_SHA256_64_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")


def _validate_segment(seg: str, *, context: str) -> str:
    if not seg or seg in {".", ".."} or seg.lower().endswith(".md") or not _SEGMENT_RE.fullmatch(seg):
        raise ValidationError(
            f"Invalid {context} segment {seg!r}: expected [a-z0-9][a-z0-9._-]{{0,63}} without '.md'."
        )
    return seg


def parse_memory_uri(raw: str) -> MemoryUri:
    """Parse and validate canonical memory://<namespace>/<segment>(/<segment>)* URI."""
    if not isinstance(raw, str) or not raw:
        raise ValidationError("Memory URI must be a non-empty string.")
    if any(ch.isspace() or ch in {"\x00", "\\", "%", "#", "?"} for ch in raw):
        raise ValidationError(f"Invalid memory URI {raw!r}: contains forbidden characters.")
    if len(raw) > MAX_URI_LENGTH:
        raise ValidationError(f"Memory URI exceeds {MAX_URI_LENGTH} characters.")
    if not raw.startswith("memory://"):
        raise ValidationError(f"Invalid memory URI {raw!r}: must start with 'memory://'.")
    rest = raw[len("memory://") :]
    parts = rest.split("/")
    if len(parts) < 2:
        raise ValidationError(
            f"Invalid memory URI {raw!r}: must include namespace and at least one subpath segment."
        )
    for seg in parts:
        _validate_segment(seg, context="URI")
    namespace = parts[0]
    rel_path = f"{'/'.join(parts)}.md"
    return MemoryUri(raw=raw, namespace=namespace, rel_path=rel_path)


def validate_namespace(raw: str) -> str:
    """Validate a single memory namespace segment."""
    if not isinstance(raw, str):
        raise ValidationError("Namespace must be a string.")
    return _validate_segment(raw, context="namespace")


def validate_sha256(raw: str) -> str:
    """Validate a strict 64-character hex SHA-256 digest and normalize to lowercase."""
    if not isinstance(raw, str) or not _SHA256_64_RE.fullmatch(raw.strip()):
        raise ValidationError(
            f"Invalid sha256 digest {raw!r}: expected exactly 64 hexadecimal characters."
        )
    return raw.strip().lower()


def split_claim_check_arg(raw: str) -> tuple[str, str | None]:
    """Parse URI or URI#sha256=HEX into (canonical_uri, validated_sha256 | None)."""
    if not isinstance(raw, str) or not raw:
        raise ValidationError("URI argument must be a non-empty string.")
    if "#" not in raw:
        return (parse_memory_uri(raw).raw, None)
    uri_part, _, frag = raw.partition("#")
    parsed = parse_memory_uri(uri_part)
    if not frag.startswith("sha256="):
        raise ValidationError(
            f"Invalid URI fragment in {raw!r}: expected '#sha256=<64-hex>'."
        )
    digest = validate_sha256(frag[len("sha256=") :])
    return (parsed.raw, digest)


def parse_actor_id(raw: str) -> str:
    """Validate polymorphic actor ID: cell:<node>/<instance> | human:<id> | system:<id>."""
    if not isinstance(raw, str) or ":" not in raw:
        raise ValidationError(
            f"Invalid actor ID {raw!r}: expected 'cell:<node>/<id>', 'human:<id>', or 'system:<id>'."
        )
    scheme, _, rest = raw.strip().partition(":")
    if scheme == "cell":
        if "/" not in rest:
            raise ValidationError(
                f"Invalid cell actor ID {raw!r}: expected 'cell:<node>/<instance>'."
            )
        node, _, inst = rest.partition("/")
        if "/" in inst or not _SEGMENT_RE.fullmatch(node) or not _SEGMENT_RE.fullmatch(inst):
            raise ValidationError(
                f"Invalid cell actor ID {raw!r}: node and instance must match {_SEGMENT_RE.pattern!r}."
            )
        return f"cell:{node}/{inst}"
    if scheme in {"human", "system"}:
        if not _SEGMENT_RE.fullmatch(rest):
            raise ValidationError(
                f"Invalid {scheme} actor ID {raw!r}: identifier must match {_SEGMENT_RE.pattern!r}."
            )
        return f"{scheme}:{rest}"
    raise ValidationError(
        f"Unsupported actor scheme {scheme!r} in {raw!r}: expected 'cell', 'human', or 'system'."
    )


def validate_scope_pattern(raw: str) -> str:
    """Validate scope pattern: memory://*, memory://<prefix>/*, or exact canonical URI."""
    if not isinstance(raw, str) or not raw:
        raise ValidationError("Scope pattern must be a non-empty string.")
    if any(ch.isspace() or ch in {"\x00", "\\", "%", "#", "?"} for ch in raw):
        raise ValidationError(f"Invalid scope pattern {raw!r}: contains forbidden characters.")
    if len(raw) > MAX_URI_LENGTH:
        raise ValidationError(f"Scope pattern exceeds {MAX_URI_LENGTH} characters.")
    if raw == "memory://*":
        return raw
    if not raw.startswith("memory://"):
        raise ValidationError(f"Invalid scope pattern {raw!r}: must start with 'memory://'.")
    rest = raw[len("memory://") :]
    if rest.endswith("/*"):
        prefix = rest[:-2]
        if not prefix:
            raise ValidationError(f"Invalid scope pattern {raw!r}: empty prefix.")
        for seg in prefix.split("/"):
            _validate_segment(seg, context="scope prefix")
        return f"memory://{prefix}/*"
    return parse_memory_uri(raw).raw


def _match_patterns(patterns: tuple[str, ...], canonical_uri: str) -> bool:
    for pattern in patterns:
        if pattern == "memory://*":
            return True
        if pattern.endswith("/*"):
            if canonical_uri.startswith(pattern[:-1]):
                return True
        elif canonical_uri == pattern:
            return True
    return False


@dataclass(frozen=True)
class AccessScope:
    """Single-source-of-truth default-deny scope ACLs for read and write operations."""

    read_scopes: tuple[str, ...] = ()
    write_scopes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.read_scopes, (str, bytes)) or isinstance(self.write_scopes, (str, bytes)):
            raise ValidationError("read_scopes and write_scopes must be sequences of scope strings.")
        norm_read = tuple(dict.fromkeys(validate_scope_pattern(p) for p in self.read_scopes))
        norm_write = tuple(dict.fromkeys(validate_scope_pattern(p) for p in self.write_scopes))
        object.__setattr__(self, "read_scopes", norm_read)
        object.__setattr__(self, "write_scopes", norm_write)

    def can_read(self, uri: str | MemoryUri) -> bool:
        """Check whether read_scopes allow access to a canonical URI (rejects wildcards)."""
        canonical = uri.raw if isinstance(uri, MemoryUri) else parse_memory_uri(uri).raw
        return _match_patterns(self.read_scopes, canonical)

    def can_write(self, uri: str | MemoryUri) -> bool:
        """Check whether write_scopes allow access to a canonical URI (rejects wildcards)."""
        canonical = uri.raw if isinstance(uri, MemoryUri) else parse_memory_uri(uri).raw
        return _match_patterns(self.write_scopes, canonical)

    def can_read_namespace(self, namespace: str) -> bool:
        """Return True iff read_scopes grant full-namespace access (fail-closed for single-doc scopes)."""
        ns = validate_namespace(namespace)
        return "memory://*" in self.read_scopes or f"memory://{ns}/*" in self.read_scopes

    def can_reindex(self) -> bool:
        """Return True iff full-vault maintenance scope memory://* is in both read and write."""
        return "memory://*" in self.read_scopes and "memory://*" in self.write_scopes
