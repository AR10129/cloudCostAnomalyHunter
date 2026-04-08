"""Rule-based FinOps agent that sees only what an LLM agent sees.

It decides every action from the ``Observation`` returned by ``env.step`` and
never touches environment internals or ground-truth labels. It is used as the
reproducible baseline and as the fallback policy in ``inference.py``.

The agent ingests every observation, even ones produced by another policy's
actions, so it can take over mid-episode.
"""

from __future__ import annotations

import json
from datetime import date
from statistics import median
from typing import Any, Dict, List, Optional

PAGE_SIZE = 50
MAX_REPEATS = 2

CAUSE_BY_SERVICE = {
    "EC2": "misconfigured_autoscale",
    "Lambda": "invocation_storm",
    "S3": "egress_surge",
    "RDS": "iops_burst",
}
REMEDIATION_BY_TYPE = {
    "zombie": "terminate_instance",
    "cost_spike": "cap_concurrency",
    "overprovisioned_rds": "rightsize_instance",
    "unused_saas_seats": "reclaim_seats",
    "cross_region_waste": "colocate_or_replicate",
}

SPIKE_RATIO = 2.5
CROSS_REGION_EGRESS_GB = 1000.0
SAAS_UTILIZATION = 0.75
ZOMBIE_IDLE_DAYS = 30


def is_zombie(r: Dict[str, Any], as_of: Optional[str]) -> bool:
    """Idle on every utilization signal *and* not accessed for over 30 days."""
    idle_now = r["utilization_cpu_pct"] < 2 and r["inbound_traffic_mb"] < 1 and r["io_ops"] < 1
    if not idle_now or not as_of:
        return idle_now
    idle_days = (date.fromisoformat(as_of) - date.fromisoformat(r["last_accessed"])).days
    return idle_days > ZOMBIE_IDLE_DAYS


class HeuristicAgent:
    def __init__(self, task_name: str) -> None:
        self.task_name = task_name
        self.resources: Dict[str, Dict[str, Any]] = {}
        self.saas: Optional[List[Dict[str, Any]]] = None
        self.groups: Optional[Dict[str, Dict[str, Any]]] = None
        self.rows: Dict[str, Dict[str, float]] = {}
        self.row_totals: Dict[str, int] = {}
        self.recommended: set = set()
        self.issued: Dict[str, int] = {}
        self._last_billing_filter: Dict[str, Any] = {}
        self.as_of: Optional[str] = None

    # -------------------------------------------------------------- public

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        self._ingest(obs)
        flagged = {f["resource_id"] for f in obs.get("flagged_so_far", [])}
        decide = {
            "task1_zombie": self._task1,
            "task2_spike_rca": self._task2,
            "task3_full_audit": self._task3,
        }[self.task_name]
        action = decide(flagged)
        return self._guard(action)

    # -------------------------------------------------------------- memory

    def _ingest(self, obs: Dict[str, Any]) -> None:
        date_range = (obs.get("billing_summary") or {}).get("date_range") or []
        if date_range:
            self.as_of = date_range[-1]
        for r in obs.get("infra_query_results") or []:
            self.resources[r["resource_id"]] = r
        if obs.get("infra_query_result"):
            r = obs["infra_query_result"]
            self.resources[r["resource_id"]] = r
        if obs.get("saas_query_results") is not None:
            self.saas = obs["saas_query_results"]

        results = obs.get("recent_query_results") or []
        if results and "mean_cost_usd" in results[0] and "resource_id" in results[0]:
            self.groups = {g["resource_id"]: g for g in results}
        elif results and "cost_usd" in results[0]:
            rid = self._last_billing_filter.get("resource_id")
            if rid and set(self._last_billing_filter) == {"resource_id"}:
                self.row_totals[rid] = int(obs.get("recent_query_total") or 0)
            for row in results:
                self.rows.setdefault(row["resource_id"], {})[row["date"]] = float(row["cost_usd"])

    def _guard(self, action: Dict[str, Any]) -> Dict[str, Any]:
        key = json.dumps(action, sort_keys=True)
        self.issued[key] = self.issued.get(key, 0) + 1
        if self.issued[key] > MAX_REPEATS and action["action_type"] != "submit_report":
            return {"action_type": "submit_report"}
        if action["action_type"] == "query_billing":
            self._last_billing_filter = dict(action.get("filter", {}))
        if action["action_type"] == "recommend_action":
            self.recommended.add(action["resource_id"])
        return action

    # --------------------------------------------------------------- tasks

    def _task1(self, flagged: set) -> Dict[str, Any]:
        if not self.resources:
            return {"action_type": "query_infra", "filter": {}}
        for rid, r in self.resources.items():
            if rid not in flagged and is_zombie(r, self.as_of):
                return _flag(rid, "zombie", "high", "near-zero CPU, no inbound traffic and no IO")
        return {"action_type": "submit_report"}

    def _spike_candidate(self) -> Optional[Dict[str, Any]]:
        if not self.groups:
            return None
        best = max(self.groups.values(), key=lambda g: g["max_cost_usd"] / max(g["mean_cost_usd"], 1e-9))
        ratio = best["max_cost_usd"] / max(best["mean_cost_usd"], 1e-9)
        return best if ratio >= SPIKE_RATIO else None

    def _task2(self, flagged: set) -> Dict[str, Any]:
        if self.groups is None:
            return {"action_type": "query_billing", "filter": {}, "group_by": "resource_id"}
        spike = self._spike_candidate()
        if spike is None:
            return {"action_type": "submit_report"}
        rid = spike["resource_id"]

        if rid not in self.resources:
            return {"action_type": "query_infra", "resource_id": rid}
        have = len(self.rows.get(rid, {}))
        total = self.row_totals.get(rid)
        if total is None or have < total:
            return {"action_type": "query_billing", "filter": {"resource_id": rid}, "offset": have}

        service = self.resources[rid]["service"]
        cause = CAUSE_BY_SERVICE.get(service, "misconfigured_autoscale")
        start, saving = _spike_window(self.rows[rid])

        if rid not in flagged:
            action = _flag(rid, "cost_spike", "critical", f"spend jumped >2x baseline from {start}")
            action.update({"root_cause_category": cause, "service": service, "spike_start_date": start})
            return action
        if rid not in self.recommended:
            return {
                "action_type": "recommend_action",
                "resource_id": rid,
                "action_type_detail": "cap_autoscale",
                "estimated_saving_usd": saving,
            }
        return {
            "action_type": "submit_report",
            "report": {
                "spike_start_date": start,
                "service": service,
                "root_cause_category": cause,
                "estimated_saving_usd": saving,
            },
        }

    def _task3(self, flagged: set) -> Dict[str, Any]:
        if not self.resources:
            return {"action_type": "query_infra", "filter": {}}
        if self.saas is None:
            return {"action_type": "query_saas"}
        if self.groups is None:
            return {"action_type": "query_billing", "filter": {}, "group_by": "resource_id"}

        findings: List[Dict[str, Any]] = []
        for rid, r in self.resources.items():
            if r["service"] == "EC2" and is_zombie(r, self.as_of):
                findings.append(_flag(rid, "zombie", "high", "idle EC2: no CPU, traffic or IO"))
            if r["service"] == "RDS" and r["utilization_cpu_pct"] < 10 and r["daily_cost"] > 35:
                findings.append(_flag(rid, "overprovisioned_rds", "medium", "expensive RDS under 10% CPU"))
            if r.get("cross_region_egress_gb", 0.0) > CROSS_REGION_EGRESS_GB:
                findings.append(_flag(rid, "cross_region_waste", "high", "heavy inter-region egress"))
        spike = self._spike_candidate()
        if spike is not None:
            findings.append(_flag(spike["resource_id"], "cost_spike", "critical", "short-lived multi-x spend spike"))
        for s in self.saas:
            if s["seats_active"] / max(1, s["seats_purchased"]) < SAAS_UTILIZATION:
                findings.append(_flag(s["resource_id"], "unused_saas_seats", "medium", "seat utilization under 75%"))

        for f in findings:
            if f["resource_id"] not in flagged:
                return f
        for f in findings:
            if f["resource_id"] not in self.recommended:
                return {
                    "action_type": "recommend_action",
                    "resource_id": f["resource_id"],
                    "action_type_detail": REMEDIATION_BY_TYPE[f["anomaly_type"]],
                    "estimated_saving_usd": 0.0,
                }
        return {"action_type": "submit_report"}


def _flag(rid: str, anomaly_type: str, severity: str, reasoning: str) -> Dict[str, Any]:
    return {
        "action_type": "flag_anomaly",
        "resource_id": rid,
        "anomaly_type": anomaly_type,
        "severity": severity,
        "reasoning": reasoning,
    }


def _spike_window(costs_by_date: Dict[str, float]) -> tuple:
    """Return (first spike date, spend above pre-spike baseline during the spike)."""
    dates = sorted(costs_by_date)
    typical = median(costs_by_date.values())
    spike_dates = [d for d in dates if costs_by_date[d] > 2 * typical]
    if not spike_dates:
        return dates[-1], 0.0
    start = spike_dates[0]
    pre = [costs_by_date[d] for d in dates if d < start] or [typical]
    baseline = sum(pre) / len(pre)
    excess = sum(costs_by_date[d] - baseline for d in spike_dates)
    return start, round(excess, 2)
