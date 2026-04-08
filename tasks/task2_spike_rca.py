from __future__ import annotations

from datetime import date
from typing import Any, Dict

from ._common import clamp_score, safe_float


def _within_days(a: Any, b: str, days: int) -> bool:
    try:
        return abs((date.fromisoformat(str(a)) - date.fromisoformat(b)).days) <= days
    except ValueError:
        return False


def grade(submission: Dict[str, Any], labels: Dict[str, Any]) -> float:
    report = submission.get("report", {}) or {}
    score = 0.0

    if _within_days(report.get("spike_start_date"), labels["spike_start_date"], 2):
        score += 0.25
    if report.get("service") == labels["service"]:
        score += 0.25
    if report.get("root_cause_category") == labels["root_cause_category"]:
        score += 0.25

    est = safe_float(report.get("estimated_saving_usd"))
    true = float(labels["true_saving_usd"])
    if true > 0 and abs(est - true) / true <= 0.2:
        score += 0.25

    return clamp_score(score)
