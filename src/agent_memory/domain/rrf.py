"""Pure Reciprocal Rank Fusion (RRF) and vector math helpers (stdlib only)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from agent_memory.domain.models import ValidationError


def normalize_vector(vec: Sequence[float]) -> tuple[float, ...]:
    """Validate and L2-normalize a numeric embedding vector."""
    if isinstance(vec, (str, bytes)) or not vec:
        raise ValidationError("Embedding vector must be a non-empty numeric sequence.")
    floats: list[float] = []
    for val in vec:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValidationError("Embedding vector elements must be numbers.")
        f = float(val)
        if not math.isfinite(f):
            raise ValidationError("Embedding vector contains non-finite values.")
        floats.append(f)
    norm = math.sqrt(sum(x * x for x in floats))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValidationError("Embedding vector must have positive finite L2 norm.")
    return tuple(x / norm for x in floats)


def cosine_dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product of two equal-length unit-normalized vectors."""
    if not a or len(a) != len(b):
        raise ValidationError(
            f"Vector dimension mismatch: {len(a)} != {len(b)}."
        )
    return sum(x * y for x, y in zip(a, b))


def rrf_fuse(
    bm25_uris: Sequence[str],
    vector_uris: Sequence[str],
    *,
    k: int = 60,
    limit: int = 10,
) -> list[tuple[str, float, int | None, int | None]]:
    """Fuse ranked URI lists with Reciprocal Rank Fusion and (-score, uri) tie-breaking."""
    if k <= 0:
        raise ValidationError("RRF constant k must be positive.")
    if limit <= 0:
        raise ValidationError("RRF limit must be positive.")

    bm25_ranks: dict[str, int] = {}
    for rank, uri in enumerate(bm25_uris, start=1):
        if uri not in bm25_ranks:
            bm25_ranks[uri] = rank

    vector_ranks: dict[str, int] = {}
    for rank, uri in enumerate(vector_uris, start=1):
        if uri not in vector_ranks:
            vector_ranks[uri] = rank

    scores: list[tuple[str, float, int | None, int | None]] = []
    for uri in set(bm25_ranks) | set(vector_ranks):
        r_bm25 = bm25_ranks.get(uri)
        r_vec = vector_ranks.get(uri)
        score = 0.0
        if r_bm25 is not None:
            score += 1.0 / (k + r_bm25)
        if r_vec is not None:
            score += 1.0 / (k + r_vec)
        scores.append((uri, score, r_bm25, r_vec))

    scores.sort(key=lambda item: (-item[1], item[0]))
    return scores[:limit]
