from env.environment import CloudCostEnv
from tasks import task1_zombie, task2_spike_rca, task3_full_audit


def _flag(rid, anomaly_type="zombie", severity="high", **extra):
    return {"action_type": "flag_anomaly", "resource_id": rid, "anomaly_type": anomaly_type,
            "severity": severity, "reasoning": "test", **extra}


def test_task1_perfect_via_public_actions() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    for rid in env.ground_truth()["zombies"]:
        env.step(_flag(rid))
    _, _, _, info = env.step({"action_type": "submit_report"})
    assert 0.99 <= info["final_score"] < 1.0


def test_task1_partial_credit_and_false_positives() -> None:
    labels = {"zombies": ["a", "b", "c"]}
    assert abs(task1_zombie.grade({"flags": [{"resource_id": "a"}, {"resource_id": "b"}]}, labels) - 0.6) < 1e-9
    assert abs(task1_zombie.grade({"flags": [{"resource_id": "a"}, {"resource_id": "x"}]}, labels) - 0.2) < 1e-9
    assert task1_zombie.grade({"flags": []}, labels) < 0.01


def test_task2_perfect_via_documented_submit_report() -> None:
    env = CloudCostEnv(task_name="task2_spike_rca", seed=7)
    gt = env.ground_truth()
    report = {k: gt[k] for k in ("spike_start_date", "service", "root_cause_category")}
    report["estimated_saving_usd"] = gt["true_saving_usd"]
    _, _, _, info = env.step({"action_type": "submit_report", "report": report})
    assert 0.99 <= info["final_score"] < 1.0


def test_task2_saving_label_matches_generated_data() -> None:
    env = CloudCostEnv(task_name="task2_spike_rca", seed=7)
    gt = env.ground_truth()
    rows = [r for r in env._state["billing_rows"] if r["resource_id"] == gt["resource_id"]]
    pre = [r["cost_usd"] for r in rows if r["date"] < gt["spike_start_date"]]
    baseline = sum(pre) / len(pre)
    spike = [r["cost_usd"] - baseline for r in rows if r["date"] >= gt["spike_start_date"] and r["cost_usd"] > 2 * baseline]
    assert abs(sum(spike) - gt["true_saving_usd"]) / gt["true_saving_usd"] < 0.01


def test_task2_malformed_report_does_not_crash() -> None:
    labels = {"spike_start_date": "2025-05-23", "service": "S3", "root_cause_category": "egress_surge",
              "true_saving_usd": 100.0}
    score = task2_spike_rca.grade({"report": {"spike_start_date": "last tuesday", "estimated_saving_usd": "lots"}}, labels)
    assert score < 0.01


def test_task3_perfect_via_public_actions() -> None:
    env = CloudCostEnv(task_name="task3_full_audit", seed=7)
    anomalies = env.ground_truth()["anomalies"]
    for anomaly_type, payload in anomalies.items():
        env.step(_flag(payload["resource_id"], anomaly_type, payload["severity"]))
    for payload in anomalies.values():
        env.step({"action_type": "recommend_action", "resource_id": payload["resource_id"],
                  "action_type_detail": "fix", "estimated_saving_usd": 0})
    _, _, _, info = env.step({"action_type": "submit_report"})
    assert 0.99 <= info["final_score"] < 1.0


def test_task3_detection_without_remediation_caps_at_090() -> None:
    labels = CloudCostEnv(task_name="task3_full_audit", seed=7).ground_truth()
    flags = [{"resource_id": p["resource_id"], "anomaly_type": t} for t, p in labels["anomalies"].items()]
    assert abs(task3_full_audit.grade({"flags": flags}, labels) - 0.9) < 1e-9


def test_task3_accepts_anomaly_type_aliases() -> None:
    labels = CloudCostEnv(task_name="task3_full_audit", seed=7).ground_truth()
    rid = labels["anomalies"]["cost_spike"]["resource_id"]
    exact = task3_full_audit.grade({"flags": [{"resource_id": rid, "anomaly_type": "cost_spike"}]}, labels)
    alias = task3_full_audit.grade({"flags": [{"resource_id": rid, "anomaly_type": "Spike"}]}, labels)
    assert exact == alias
