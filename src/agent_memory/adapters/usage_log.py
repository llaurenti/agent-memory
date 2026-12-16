"""Append-only JSONL usage telemetry adapter (outside the Git-tracked Markdown vault)."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path

from agent_memory.domain import (
    StorageError,
    UsageEvent,
    UsageStatsRow,
    ValidationError,
    parse_actor_id,
    parse_memory_uri,
    validate_optional_id,
    validate_usage_op,
)


def _check_not_inside_vault(log_path: Path, vault_root: Path | None) -> None:
    if vault_root is None:
        return
    vault_res = vault_root.resolve()
    log_res = log_path.resolve()
    if log_res == vault_res or log_res.is_relative_to(vault_res):
        raise ValidationError("Usage log path must not be inside vault_root.")


def _validate_event(event: UsageEvent) -> UsageEvent:
    if not isinstance(event.ts, str) or not event.ts.strip():
        raise ValidationError("UsageEvent.ts must be a non-empty timestamp string.")
    if any(ch in event.ts for ch in ("\x00", "\r", "\n")):
        raise ValidationError("UsageEvent.ts must not contain control characters.")
    op = validate_usage_op(event.op)
    uri = parse_memory_uri(event.uri).raw
    actor = parse_actor_id(event.actor)
    trace_id = validate_optional_id(event.trace_id, "trace_id")
    return UsageEvent(ts=event.ts.strip(), op=op, uri=uri, actor=actor, trace_id=trace_id)


class JsonlUsageLog:
    """Implements UsageLogPort over an append-only JSONL file with O_NOFOLLOW + flock."""

    def __init__(self, log_path: Path, *, vault_root: Path | None = None) -> None:
        self._path = log_path
        self._vault_root = vault_root
        _check_not_inside_vault(self._path, self._vault_root)

    def append(self, event: UsageEvent) -> None:
        _check_not_inside_vault(self._path, self._vault_root)
        clean = _validate_event(event)
        payload = (
            json.dumps(
                {
                    "ts": clean.ts,
                    "op": clean.op,
                    "uri": clean.uri,
                    "actor": clean.actor,
                    "trace_id": clean.trace_id,
                },
                separators=(",", ":"),
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")

        self._path.parent.mkdir(parents=True, exist_ok=True)
        _check_not_inside_vault(self._path, self._vault_root)
        try:
            fd = os.open(
                self._path,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                0o600,
            )
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise ValidationError("Usage log file must not be a symlink.") from exc
            raise StorageError(f"Failed opening usage log for append: {exc}") from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValidationError("Usage log path must be a regular file.")
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                view = memoryview(payload)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise StorageError("Short write appending to usage log.")
                    written += n
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as exc:
            raise StorageError(f"Failed appending to usage log: {exc}") from exc
        finally:
            os.close(fd)

    def iter_events(self) -> Iterator[UsageEvent]:
        _check_not_inside_vault(self._path, self._vault_root)
        try:
            fd = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise ValidationError("Usage log file must not be a symlink.") from exc
            raise StorageError(f"Failed opening usage log for read: {exc}") from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                os.close(fd)
                raise ValidationError("Usage log path must be a regular file.")
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
                raw_lines = fh.readlines()
        except OSError as exc:
            raise StorageError(f"Failed reading usage log: {exc}") from exc

        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError("JSONL line is not an object.")
                ev = _validate_event(
                    UsageEvent(
                        ts=obj.get("ts", ""),
                        op=obj.get("op", ""),
                        uri=obj.get("uri", ""),
                        actor=obj.get("actor", ""),
                        trace_id=obj.get("trace_id", ""),
                    )
                )
            except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
                continue
            yield ev

    def aggregate(self) -> list[UsageStatsRow]:
        counts: dict[str, tuple[int, int, int, str]] = {}
        for ev in self.iter_events():
            inj, fetch, cite, last_ts = counts.get(ev.uri, (0, 0, 0, ""))
            if ev.op == "inject":
                inj += 1
            elif ev.op == "get":
                fetch += 1
            elif ev.op == "cite":
                cite += 1
            if ev.ts > last_ts:
                last_ts = ev.ts
            counts[ev.uri] = (inj, fetch, cite, last_ts)

        return [
            UsageStatsRow(
                uri=uri,
                inject_count=inj,
                fetch_count=fetch,
                cite_count=cite,
                last_used_at=last_ts,
            )
            for uri, (inj, fetch, cite, last_ts) in sorted(counts.items(), key=lambda pair: pair[0])
        ]
