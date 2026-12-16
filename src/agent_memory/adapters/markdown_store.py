"""Git-backed Markdown vault store with lstat/O_NOFOLLOW, flock, and atomic writes."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import stat
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from agent_memory.adapters.frontmatter import (
    parse_markdown_document,
    serialize_markdown_document,
)
from agent_memory.domain import (
    DEFAULT_MAX_DOCUMENT_BYTES,
    DocumentMeta,
    DocumentRecord,
    DocumentTooLargeError,
    MemoryUri,
    PreconditionFailedError,
    StorageError,
    ValidationError,
    parse_memory_uri,
    validate_namespace,
)


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class MarkdownVaultStore:
    """Implements DocumentStorePort over UTF-8 Markdown files under vault_root."""

    def __init__(
        self,
        vault_root: Path,
        *,
        max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES,
    ) -> None:
        self._root = vault_root
        self._max_bytes = max_document_bytes

    def _root_resolved(self) -> Path:
        if self._root.exists():
            st = os.lstat(self._root)
            if stat.S_ISLNK(st.st_mode):
                raise ValidationError("Vault root must not be a symlink.")
            if not stat.S_ISDIR(st.st_mode):
                raise ValidationError("Vault root must be a directory.")
        return self._root.resolve()

    def _target_for_rel(self, rel_path: str, *, check_target_file: bool = True) -> Path:
        root_res = self._root_resolved()
        cur = self._root
        parts = rel_path.split("/")
        for idx, part in enumerate(parts):
            cur = cur / part
            is_last = idx == len(parts) - 1
            if is_last and not check_target_file:
                break
            try:
                st = os.lstat(cur)
            except FileNotFoundError:
                break
            except OSError as exc:
                raise StorageError(f"Failed to stat vault path {rel_path}: {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise ValidationError(f"Symlink rejected in vault path: {rel_path}")
            if not is_last and not stat.S_ISDIR(st.st_mode):
                raise ValidationError(f"Non-directory component in vault path: {rel_path}")
            if is_last and not stat.S_ISREG(st.st_mode):
                raise ValidationError(f"Target path is not a regular file: {rel_path}")
        target = self._root / rel_path
        if not target.resolve().is_relative_to(root_res):
            raise ValidationError(f"Path escapes vault root: {rel_path}")
        return target

    def _target_for(self, uri: MemoryUri, *, check_target_file: bool = True) -> Path:
        return self._target_for_rel(uri.rel_path, check_target_file=check_target_file)

    @contextmanager
    def write_lock(self) -> Iterator[None]:
        self._root.mkdir(parents=True, exist_ok=True)
        self._root_resolved()
        lock_path = self._root / ".agent-memory.lock"
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise ValidationError("Vault lockfile must not be a symlink.") from exc
            raise StorageError(f"Could not open vault lockfile: {exc}") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def read_raw_bytes(self, uri: MemoryUri) -> bytes | None:
        target = self._target_for(uri, check_target_file=True)
        try:
            fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise ValidationError(f"Symlink rejected on read: {uri.rel_path}") from exc
            raise StorageError(f"Failed to open {uri.rel_path}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValidationError(f"Non-regular file rejected: {uri.rel_path}")
            with os.fdopen(fd, "rb") as fh:
                return fh.read()
        except OSError as exc:
            raise StorageError(f"Failed to read {uri.rel_path}: {exc}") from exc

    def read_document(self, uri: MemoryUri) -> tuple[DocumentRecord, bytes] | None:
        raw_bytes = self.read_raw_bytes(uri)
        if raw_bytes is None:
            return None
        return (parse_markdown_document(raw_bytes, uri), raw_bytes)

    def write_document(
        self,
        doc: DocumentRecord,
        *,
        create_only: bool = False,
    ) -> tuple[DocumentMeta, bytes]:
        uri = parse_memory_uri(doc.meta.uri)
        target = self._target_for(uri, check_target_file=True)
        raw_bytes = serialize_markdown_document(doc)
        if len(raw_bytes) > self._max_bytes:
            raise DocumentTooLargeError(
                f"Document {uri.raw} size {len(raw_bytes)} exceeds limit {self._max_bytes} bytes."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        self._target_for(uri, check_target_file=True)

        tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_path = target.parent / tmp_name
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            raise StorageError(f"Could not create temp file for {uri.rel_path}: {exc}") from exc

        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            _unlink_quiet(tmp_path)
            raise StorageError(f"Failed writing temp file for {uri.rel_path}: {exc}") from exc

        if create_only:
            try:
                os.link(tmp_path, target)
            except FileExistsError as exc:
                raise PreconditionFailedError(f"Document already exists: {uri.raw}") from exc
            except OSError as exc:
                raise StorageError(f"Failed atomic create-link for {uri.rel_path}: {exc}") from exc
            finally:
                _unlink_quiet(tmp_path)
        else:
            try:
                os.replace(tmp_path, target)
            except OSError as exc:
                _unlink_quiet(tmp_path)
                raise StorageError(f"Failed atomic replace for {uri.rel_path}: {exc}") from exc

        digest = hashlib.sha256(raw_bytes).hexdigest()
        saved_meta = replace(doc.meta, sha256=digest, size_bytes=len(raw_bytes))
        return (saved_meta, raw_bytes)

    def delete_document(self, uri: MemoryUri) -> bool:
        target = self._target_for(uri, check_target_file=True)
        try:
            target.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise StorageError(f"Failed deleting {uri.rel_path}: {exc}") from exc

    def iter_documents(self) -> Iterator[tuple[DocumentRecord, bytes] | tuple[str, str]]:
        if not self._root.exists():
            return
        self._root_resolved()
        for dirpath, dirnames, filenames in os.walk(self._root, followlinks=False):
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if dname.startswith("."):
                    continue
                sub = Path(dirpath) / dname
                if sub.is_symlink():
                    rel_dir = sub.relative_to(self._root).as_posix()
                    yield ("warning", f"Skipped symlink directory: {rel_dir}")
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if fname.startswith(".") or not fname.endswith(".md"):
                    continue
                full = Path(dirpath) / fname
                rel = full.relative_to(self._root).as_posix()
                if full.is_symlink():
                    yield ("warning", f"Skipped symlink file: {rel}")
                    continue
                if "/" not in rel:
                    yield ("warning", f"Skipped root-level markdown without namespace: {rel}")
                    continue
                if rel.count("/") == 1 and fname == "INDEX.md":
                    continue
                try:
                    uri = parse_memory_uri(f"memory://{rel[:-3]}")
                    raw_bytes = self.read_raw_bytes(uri)
                    if raw_bytes is None:
                        continue
                    doc = parse_markdown_document(raw_bytes, uri)
                except (ValidationError, StorageError) as exc:
                    yield ("warning", f"Skipped invalid document {rel}: {exc}")
                    continue
                yield (doc, raw_bytes)

    def write_namespace_index(self, namespace: str, content: str) -> None:
        """Atomically persist deterministic <namespace>/INDEX.md (symlink-safe)."""
        ns = validate_namespace(namespace)
        if not isinstance(content, str):
            raise ValidationError("Index content must be a string.")
        rel_path = f"{ns}/INDEX.md"
        target = self._target_for_rel(rel_path, check_target_file=True)
        raw_bytes = content.replace("\r\n", "\n").encode("utf-8")
        if len(raw_bytes) > self._max_bytes:
            raise DocumentTooLargeError(
                f"Index {rel_path} size {len(raw_bytes)} exceeds limit {self._max_bytes} bytes."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        self._target_for_rel(rel_path, check_target_file=True)

        tmp_name = f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp_path = target.parent / tmp_name
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except OSError as exc:
            raise StorageError(f"Could not create temp file for {rel_path}: {exc}") from exc

        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            _unlink_quiet(tmp_path)
            raise StorageError(f"Failed writing temp file for {rel_path}: {exc}") from exc

        try:
            os.replace(tmp_path, target)
        except OSError as exc:
            _unlink_quiet(tmp_path)
            raise StorageError(f"Failed atomic replace for {rel_path}: {exc}") from exc

    def read_namespace_index(self, namespace: str) -> str | None:
        """Read <namespace>/INDEX.md with O_NOFOLLOW symlink protection, or None if absent."""
        ns = validate_namespace(namespace)
        rel_path = f"{ns}/INDEX.md"
        target = self._target_for_rel(rel_path, check_target_file=True)
        try:
            fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise ValidationError(f"Symlink rejected on read: {rel_path}") from exc
            raise StorageError(f"Failed to open {rel_path}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValidationError(f"Non-regular file rejected: {rel_path}")
            with os.fdopen(fd, "rb") as fh:
                raw_bytes = fh.read()
        except OSError as exc:
            raise StorageError(f"Failed to read {rel_path}: {exc}") from exc
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError(f"Namespace index {rel_path} is not valid UTF-8.") from exc
