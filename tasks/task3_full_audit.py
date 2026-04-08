from __future__ import annotations

from typing import Any, Dict

from env.models import normalize_anomaly_type

from ._common import clamp_score

REMEDIATION_PER_ANOMALY = 0.02
REMEDIATION_CAP = 0.10
FP_PENALTY = 0.05
FP_PENALTY_CAP = 0.25


def grade(submission: Dict[str, Any], labels: Dict[str, Any]) -> float:
    """Detection (70%) + classification (30%) per anomaly, weighted by severity
    (weights sum to 0.9), plus up to 0.10 for remediation recommendations on
    correctly detected anomalies, minus false positives."""
    flags = submission.get("flags", [])
    recommended_ids = {r.get("resource_id") for r in submission.get("recommendations", [])}

    anomalies = labels["anomalies"]
    weights = labels["severity_weights"]
    by_resource = {f.get("resource_id"): f for f in flags}

    raw = 0.0
    remediated = 0
    for anomaly_type, payload in anomalies.items():
        rid = payload["resource_id"]
        if rid not in by_resource:
            continue
        w = weights[payload["severity"]]
        raw += 0.70 * w
        if normalize_anomaly_type(str(by_resource[rid].get("anomaly_type", ""))) == anomaly_type:
            raw += 0.30 * w
        if rid in recommended_ids:
            remediated += 1

    valid_ids = {payload["resource_id"] for payload in anomalies.values()}
    false_positives = len({f.get("resource_id") for f in flags} - valid_ids)

    raw -= min(FP_PENALTY_CAP, FP_PENALTY * false_positives)
    raw += min(REMEDIATION_CAP, REMEDIATION_PER_ANOMALY * remediated)
    return clamp_score(raw)
