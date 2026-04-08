from __future__ import annotations

# Validators require task scores strictly inside (0, 1); keep that clamp in one place.
SCORE_EPS = 1e-3


def clamp_score(score: float) -> float:
    return min(1.0 - SCORE_EPS, max(SCORE_EPS, score))


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
