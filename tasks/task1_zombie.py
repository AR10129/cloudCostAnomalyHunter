from __future__ import annotations

from typing import Any, Dict

from ._common import clamp_score

_PARTIAL = {3: 1.0, 2: 0.6, 1: 0.3, 0: 0.0}


def grade(submission: Dict[str, Any], labels: Dict[str, Any]) -> float:
    flagged_ids = {f.get("resource_id") for f in submission.get("flags", [])}
    zombies = set(labels["zombies"])

    tp = len(flagged_ids & zombies)
    fp = len(flagged_ids - zombies)
    return clamp_score(_PARTIAL[tp] - 0.1 * fp)
