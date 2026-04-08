"""Synthetic NovaTech billing, infra and SaaS data.

Everything that defines an anomaly (which resources, when a spike starts, how
long and how large it is, which SaaS tool is over-licensed) is drawn from the
seed, so labels cannot be memorized across seeds. Each task also contains
decoys: resources that look suspicious on one signal but are healthy, so a
single threshold is not enough.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any, Dict, List, Set

from .models import ROOT_CAUSES

SEVERITY_WEIGHTS = {"critical": 0.30, "high": 0.20, "medium": 0.10}
ANOMALY_SEVERITY = {
    "zombie": "high",
    "cost_spike": "critical",
    "overprovisioned_rds": "medium",
    "unused_saas_seats": "medium",
    "cross_region_waste": "high",
}
ZOMBIE_IDLE_DAYS = 30


def _date_range(days: int, start: date) -> List[str]:
    return [(start + timedelta(days=i)).isoformat() for i in range(days)]


def _iso(d: date) -> str:
    return d.isoformat()


def _unique_id(rng: random.Random, prefix: str, used: Set[str]) -> str:
    while True:
        rid = f"{prefix}-{rng.randrange(16**4):04x}"
        if rid not in used:
            used.add(rid)
            return rid


def _base_billing_rows(rng: random.Random, resources: List[Dict[str, Any]], days: int, start: date) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for d in _date_range(days, start):
        for res in resources:
            base = res.get("daily_cost", 8.0)
            jitter = rng.uniform(-0.2, 0.2) * base
            rows.append(
                {
                    "date": d,
                    "service": res["service"],
                    "resource_id": res["resource_id"],
                    "region": res["region"],
                    "cost_usd": round(max(0.1, base + jitter), 2),
                    "tags": {"team": res.get("owner", "platform")},
                }
            )
    return rows


def _inject_spike(
    rng: random.Random, billing: List[Dict[str, Any]], rid: str, window: tuple, low: float, high: float
) -> float:
    """Multiply ``rid``'s cost inside ``window``; return spend above the pre-spike baseline."""
    pre = [r["cost_usd"] for r in billing if r["resource_id"] == rid and r["date"] < window[0]]
    baseline = sum(pre) / len(pre)
    excess = 0.0
    for row in billing:
        if row["resource_id"] == rid and window[0] <= row["date"] <= window[1]:
            row["cost_usd"] = round(row["cost_usd"] * rng.uniform(low, high), 2)
            excess += row["cost_usd"] - baseline
    return round(excess, 2)


def _inject_blip(rng: random.Random, billing: List[Dict[str, Any]], rid: str, day: str) -> None:
    """One-day, moderate cost bump: noise, not an anomaly."""
    for row in billing:
        if row["resource_id"] == rid and row["date"] == day:
            row["cost_usd"] = round(row["cost_usd"] * rng.uniform(2.0, 2.4), 2)


def _healthy_resource(rng: random.Random, rid: str, service: str, as_of: date, regions: List[str], owners: List[str]) -> Dict[str, Any]:
    return {
        "resource_id": rid,
        "service": service,
        "region": rng.choice(regions),
        "owner": rng.choice(owners),
        "launched_at": _iso(as_of - timedelta(days=rng.randint(120, 600))),
        "last_accessed": _iso(as_of - timedelta(days=rng.randint(0, 10))),
        "utilization_cpu_pct": round(rng.uniform(12.0, 80.0), 2),
        "inbound_traffic_mb": round(rng.uniform(10.0, 2000.0), 2),
        "io_ops": rng.randint(100, 12000),
        "daily_cost": round(rng.uniform(4.0, 38.0), 2),
        "cross_region_egress_gb": round(rng.uniform(0.0, 60.0), 2),
    }


def _make_zombie(rng: random.Random, r: Dict[str, Any], as_of: date) -> None:
    idle_days = rng.randint(ZOMBIE_IDLE_DAYS + 5, 200)
    r.update(
        {
            "service": "EC2",
            "launched_at": _iso(as_of - timedelta(days=idle_days + rng.randint(30, 300))),
            "last_accessed": _iso(as_of - timedelta(days=idle_days)),
            "utilization_cpu_pct": round(rng.uniform(0.1, 1.5), 2),
            "inbound_traffic_mb": 0.0,
            "io_ops": 0,
        }
    )


def _make_batch_decoy(rng: random.Random, r: Dict[str, Any], as_of: date) -> None:
    """Looks idle in the snapshot (nightly job between runs) but was used yesterday."""
    r.update(
        {
            "service": "EC2",
            "last_accessed": _iso(as_of - timedelta(days=rng.randint(0, 2))),
            "utilization_cpu_pct": round(rng.uniform(0.1, 1.5), 2),
            "inbound_traffic_mb": 0.0,
            "io_ops": 0,
        }
    )


# ---------------------------------------------------------------------- tasks


def generate_task1(seed: int = 7) -> Dict[str, Any]:
    rng = random.Random(seed)
    days = 90
    start = date(2025, 10, 1)
    as_of = start + timedelta(days=days - 1)
    used: Set[str] = set()

    n = rng.randint(14, 20)
    resources = [
        _healthy_resource(rng, _unique_id(rng, "ec2", used), "EC2", as_of, ["us-east-1", "us-west-2", "eu-west-1"], ["ml", "backend", "analytics"])
        for _ in range(n)
    ]
    for r in resources:
        r["daily_cost"] = round(rng.uniform(6.0, 22.0), 2)

    picks = rng.sample(range(n), 6)
    zombie_idx, batch_idx, low_idx = picks[:3], picks[3:5], picks[5]
    for i in zombie_idx:
        _make_zombie(rng, resources[i], as_of)
    for i in batch_idx:
        _make_batch_decoy(rng, resources[i], as_of)
    # Low CPU but clearly serving traffic.
    resources[low_idx].update({"utilization_cpu_pct": round(rng.uniform(0.5, 1.9), 2), "inbound_traffic_mb": round(rng.uniform(5.0, 80.0), 2), "io_ops": rng.randint(20, 300)})

    billing = _base_billing_rows(rng, resources, days=days, start=start)
    return {
        "task": "task1_zombie",
        "billing": billing,
        "infra_snapshot": resources,
        "saas_licenses": [],
        "labels": {"zombies": sorted(resources[i]["resource_id"] for i in zombie_idx)},
    }


_SPIKE_VARIANTS = [
    ("EC2", "misconfigured_autoscale", "ec2-asg"),
    ("S3", "egress_surge", "s3-bucket"),
    ("Lambda", "invocation_storm", "lambda-fn"),
    ("RDS", "iops_burst", "rds-db"),
]


def generate_task2(seed: int = 7) -> Dict[str, Any]:
    rng = random.Random(seed + 1)
    days = 180
    start = date(2025, 1, 1)
    as_of = start + timedelta(days=days - 1)
    dates = _date_range(days, start)
    used: Set[str] = set()

    service, cause, prefix = rng.choice(_SPIKE_VARIANTS)
    rid = _unique_id(rng, prefix, used)
    resources = [_healthy_resource(rng, rid, service, as_of, ["us-east-1"], ["platform"])]
    resources[0]["daily_cost"] = round(rng.uniform(15.0, 35.0), 2)
    for _ in range(rng.randint(3, 5)):
        other_service, _, other_prefix = rng.choice(_SPIKE_VARIANTS)
        resources.append(_healthy_resource(rng, _unique_id(rng, other_prefix, used), other_service, as_of, ["us-east-1", "us-west-2"], ["backend", "analytics", "ml"]))
    rng.shuffle(resources)

    billing = _base_billing_rows(rng, resources, days=days, start=start)

    spike_start_idx = rng.randint(60, days - 15)
    spike_end_idx = spike_start_idx + rng.randint(5, 12) - 1
    window = (dates[spike_start_idx], dates[spike_end_idx])
    true_saving = _inject_spike(rng, billing, rid, window, 3.0, 5.0)

    # Decoys: a one-day blip on another resource and organic growth on a third.
    others = [r["resource_id"] for r in resources if r["resource_id"] != rid]
    blip_rid, growth_rid = rng.sample(others, 2)
    _inject_blip(rng, billing, blip_rid, dates[rng.randint(20, days - 1)])
    growth = rng.uniform(1.3, 1.6)
    for row in billing:
        if row["resource_id"] == growth_rid:
            frac = dates.index(row["date"]) / (days - 1)
            row["cost_usd"] = round(row["cost_usd"] * (1 + (growth - 1) * frac), 2)

    return {
        "task": "task2_spike_rca",
        "billing": billing,
        "infra_snapshot": resources,
        "saas_licenses": [],
        "labels": {
            "spike_start_date": window[0],
            "spike_end_date": window[1],
            "service": service,
            "resource_id": rid,
            "root_cause_category": cause,
            "true_saving_usd": true_saving,
            "valid_root_causes": list(ROOT_CAUSES),
        },
    }


_SAAS_TOOLS = [("Zoom", 22.0), ("Notion", 12.0), ("Datadog", 30.0), ("Slack", 9.0), ("Figma", 15.0)]


def generate_task3(seed: int = 7) -> Dict[str, Any]:
    rng = random.Random(seed + 2)
    days = 365
    start = date(2025, 1, 1)
    as_of = start + timedelta(days=days - 1)
    dates = _date_range(days, start)

    n = 30
    services = ["EC2", "S3", "Lambda", "RDS", "BigQuery", "GKE"]
    resources = [
        _healthy_resource(rng, f"res-{i:03d}", rng.choice(services), as_of, ["us-east-1", "us-west-2", "eu-west-1", "asia-south1"], ["ml", "backend", "analytics", "security"])
        for i in range(n)
    ]

    (zombie_i, spike_i, rds_i, xregion_i, batch_i, cheap_rds_i, egress_i, blip_i) = rng.sample(range(n), 8)

    _make_zombie(rng, resources[zombie_i], as_of)
    resources[spike_i].update({"service": rng.choice(["Lambda", "BigQuery", "EC2"]), "daily_cost": round(rng.uniform(8.0, 20.0), 2)})
    resources[rds_i].update({"service": "RDS", "utilization_cpu_pct": round(rng.uniform(2.0, 8.0), 2), "daily_cost": round(rng.uniform(40.0, 60.0), 2)})
    resources[xregion_i].update({"service": "S3", "daily_cost": round(rng.uniform(12.0, 25.0), 2), "cross_region_egress_gb": round(rng.uniform(2500.0, 6000.0), 1)})

    # Decoys.
    _make_batch_decoy(rng, resources[batch_i], as_of)
    resources[cheap_rds_i].update({"service": "RDS", "utilization_cpu_pct": round(rng.uniform(3.0, 9.0), 2), "daily_cost": round(rng.uniform(8.0, 25.0), 2)})
    resources[egress_i].update({"service": "S3", "cross_region_egress_gb": round(rng.uniform(200.0, 600.0), 1)})

    billing = _base_billing_rows(rng, resources, days=days, start=start)

    spike_start_idx = rng.randint(30, days - 15)
    window = (dates[spike_start_idx], dates[spike_start_idx + rng.randint(5, 12) - 1])
    _inject_spike(rng, billing, resources[spike_i]["resource_id"], window, 3.5, 5.2)
    _inject_blip(rng, billing, resources[blip_i]["resource_id"], dates[rng.randint(0, days - 1)])
    for row in billing:
        if row["resource_id"] == resources[xregion_i]["resource_id"]:
            row["cost_usd"] = round(row["cost_usd"] * 1.25, 2)

    tools = rng.sample(_SAAS_TOOLS, 3)
    unused_tool = rng.randrange(3)
    saas = []
    for i, (tool, seat_price) in enumerate(tools):
        purchased = rng.randint(80, 400)
        util = rng.uniform(0.40, 0.65) if i == unused_tool else rng.uniform(0.85, 0.98)
        saas.append(
            {
                "tool": tool,
                "resource_id": f"saas-{tool.lower()}",
                "seats_purchased": purchased,
                "seats_active": int(purchased * util),
                "monthly_cost_usd": round(purchased * seat_price, 2),
            }
        )

    ids = {
        "zombie": resources[zombie_i]["resource_id"],
        "cost_spike": resources[spike_i]["resource_id"],
        "overprovisioned_rds": resources[rds_i]["resource_id"],
        "unused_saas_seats": saas[unused_tool]["resource_id"],
        "cross_region_waste": resources[xregion_i]["resource_id"],
    }
    anomalies = {t: {"resource_id": rid, "severity": ANOMALY_SEVERITY[t]} for t, rid in ids.items()}

    return {
        "task": "task3_full_audit",
        "billing": billing,
        "infra_snapshot": resources,
        "saas_licenses": saas,
        "labels": {"anomalies": anomalies, "severity_weights": dict(SEVERITY_WEIGHTS), "spike_window": list(window)},
    }
