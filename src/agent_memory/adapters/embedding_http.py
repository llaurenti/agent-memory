"""Strictly-loopback stdlib urllib embedding client (no proxies, no redirects)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from agent_memory.domain import StorageError, ValidationError, normalize_vector

EMBED_TIMEOUT_SECONDS = 5.0
MAX_EMBED_RESPONSE_BYTES = 4 * 1024 * 1024
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects fail-closed."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise ValidationError(f"HTTP {code} redirect blocked for loopback embedding endpoint.")


def _resolve_timeout(timeout_seconds: float | None) -> float:
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0.0:
            raise ValidationError("Embedding timeout_seconds must be > 0.")
        return float(timeout_seconds)
    raw_env = os.environ.get("AGENT_MEMORY_EMBED_TIMEOUT", "").strip()
    if not raw_env:
        return EMBED_TIMEOUT_SECONDS
    try:
        parsed = float(raw_env)
    except ValueError as exc:
        raise ValidationError(f"Invalid AGENT_MEMORY_EMBED_TIMEOUT: {raw_env!r}") from exc
    if parsed <= 0.0:
        raise ValidationError("AGENT_MEMORY_EMBED_TIMEOUT must be > 0.")
    return parsed


class HttpEmbeddingClient:
    """OpenAI-compatible loopback-only embedding client implementing EmbeddingPort."""

    def __init__(
        self,
        url: str,
        model: str,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        if not isinstance(url, str) or not url.strip():
            raise ValidationError("Embedding URL must be a non-empty string.")
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme not in {"http", "https"}:
            raise ValidationError(f"Unsupported embedding URL scheme: {parsed.scheme!r}")
        if parsed.username is not None or parsed.password is not None:
            raise ValidationError("Embedding URL must not contain userinfo credentials.")
        if parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValidationError(
                f"Non-loopback embedding host rejected: {parsed.hostname!r}; "
                "allowed hosts: 127.0.0.1, ::1, localhost."
            )
        if not isinstance(model, str) or not model.strip():
            raise ValidationError("Embedding model name must be a non-empty string.")

        self._url = url.strip()
        self.model = model.strip()
        self._timeout = _resolve_timeout(timeout_seconds)
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                status = getattr(resp, "status", 200)
                if status < 200 or status >= 300:
                    raise StorageError(f"Embedding endpoint returned HTTP {status}.")
                raw = resp.read(MAX_EMBED_RESPONSE_BYTES + 1)
        except ValidationError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            if 300 <= code < 400:
                raise ValidationError(f"HTTP {code} redirect blocked for loopback embedding endpoint.") from exc
            raise StorageError(f"Embedding endpoint HTTP {code}.") from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise StorageError(f"Embedding endpoint request failed: {exc}") from exc

        if len(raw) > MAX_EMBED_RESPONSE_BYTES:
            raise StorageError("Embedding response exceeded 4 MiB limit.")

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StorageError(f"Malformed embedding JSON response: {exc}") from exc

        if not isinstance(decoded, dict) or not isinstance(decoded.get("data"), list):
            raise StorageError("Embedding response missing 'data' list.")
        data = decoded["data"]
        if len(data) != len(texts):
            raise StorageError(
                f"Embedding response count mismatch: expected {len(texts)}, got {len(data)}."
            )

        ordered: list[tuple[float, ...] | None] = [None] * len(texts)
        expected_dims: int | None = None
        for fallback_idx, item in enumerate(data):
            if not isinstance(item, dict) or "embedding" not in item:
                raise StorageError("Embedding item missing 'embedding' field.")
            idx = item.get("index", fallback_idx)
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < len(texts)):
                raise StorageError(f"Invalid embedding item index: {idx!r}")
            unit = normalize_vector(item["embedding"])
            if expected_dims is None:
                expected_dims = len(unit)
            elif len(unit) != expected_dims:
                raise ValidationError(
                    f"Inconsistent embedding dimensions: expected {expected_dims}, got {len(unit)}."
                )
            ordered[idx] = unit

        if any(vec is None for vec in ordered):
            raise StorageError("Embedding response omitted an expected index.")
        return [vec for vec in ordered if vec is not None]
