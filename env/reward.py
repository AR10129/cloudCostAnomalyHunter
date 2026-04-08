from __future__ import annotations

from typing import Any, Dict, Tuple

from .models import normalize_anomaly_type

QUERY_REWARD = 0.005
NOTE_REWARD = 0.002
MAX_REWARDED_NOTES = 3
INVALID_ACTION_PENALTY = -0.02
FALSE_POSITIVE_PENALTY = -0.05
REMEDIATION_REWARD = 0.02
EFFICIENT_QUERY_BONUS = 0.05
EFFICIENT_QUERY_LIMIT = 15
STEP_PENALTY_START = 20
STEP_PENALTY = 0.002


class RewardCalculator:
    """Dense per-step shaping reward.

    Shaping is designed so it cannot be farmed: repeated queries, duplicate
    flags/recommendations and malformed actions earn nothing or a penalty.
    """

    def __init__(self) -> None:
        self.cumulative = 0.0

    @staticmethod
    def _severity_multiplier(severity: str) -> float:
        return {"critical": 1.0, "high": 0.8, "medium": 0.6, "low": 0.5}.get(severity, 0.6)

    def evaluate(
        self,
        task_name: str,
        action_type: str,
        state: Dict[str, Any],
        info: Dict[str, Any],
    ) -> Tuple[float, str]:
        reward = 0.0
        reason = "no_change"
        labels = state["labels"]

        if info.get("duplicate"):
            reward, reason = INVALID_ACTION_PENALTY, str(info.get("error", "duplicate"))
        elif action_type == "invalid":
            reward, reason = INVALID_ACTION_PENALTY, "invalid_action"
        elif action_type in {"query_billing", "query_infra", "query_saas"}:
            if info.get("repeated"):
                reason = "repeated_query"
            elif info.get("error"):
                reason = "query_miss"
            else:
                reward, reason = QUERY_REWARD, "useful_query"
        elif action_type == "write_note":
            if len(state["agent_notes"]) <= MAX_REWARDED_NOTES:
                reward, reason = NOTE_REWARD, "note_written"
        elif action_type == "flag_anomaly":
            reward, reason = self._flag_reward(task_name, info.get("flag", {}), labels)
        elif action_type == "recommend_action":
            reward, reason = self._recommend_reward(task_name, info.get("recommendation", {}), state)

        if state["step"] > STEP_PENALTY_START:
            reward -= STEP_PENALTY * (state["step"] - STEP_PENALTY_START)
            reason = f"{reason}+step_penalty"

        if action_type == "submit_report" and state["query_count"] < EFFICIENT_QUERY_LIMIT:
            reward += EFFICIENT_QUERY_BONUS
            reason = "efficient_querying_bonus" if reason == "no_change" else f"{reason}+efficient_querying_bonus"

        self.cumulative += reward
        return reward, reason

    def _flag_reward(self, task_name: str, flag: Dict[str, Any], labels: Dict[str, Any]) -> Tuple[float, str]:
        rid = flag.get("resource_id")

        if task_name == "task1_zombie":
            if rid in labels["zombies"]:
                return 0.24 * self._severity_multiplier(flag.get("severity", "medium")), "true_positive"
            return FALSE_POSITIVE_PENALTY, "false_positive"

        if task_name == "task2_spike_rca":
            if rid != labels["resource_id"]:
                return FALSE_POSITIVE_PENALTY, "false_positive"
            if flag.get("root_cause_category") == labels["root_cause_category"]:
                return 0.30, "root_cause_match"
            return 0.20, "spike_resource_identified"

        if task_name == "task3_full_audit":
            for anomaly_type, payload in labels["anomalies"].items():
                if payload["resource_id"] == rid:
                    weight = labels["severity_weights"][payload["severity"]]
                    if normalize_anomaly_type(flag.get("anomaly_type", "")) == anomaly_type:
                        return 1.0 * weight, "detection_plus_classification"
                    return 0.70 * weight, "detection_only"
            return FALSE_POSITIVE_PENALTY, "false_positive"

        return 0.0, "no_change"

    def _recommend_reward(self, task_name: str, rec: Dict[str, Any], state: Dict[str, Any]) -> Tuple[float, str]:
        labels = state["labels"]
        if task_name == "task2_spike_rca":
            est = float(rec.get("estimated_saving_usd", 0.0))
            true = float(labels["true_saving_usd"])
            if rec.get("resource_id") == labels["resource_id"] and true > 0 and abs(est - true) / true <= 0.2:
                return 0.05, "saving_estimate_accurate"
        if task_name == "task3_full_audit":
            anomaly_ids = {p["resource_id"] for p in labels["anomalies"].values()}
            flagged_ids = {f["resource_id"] for f in state["flags"]}
            rid = rec.get("resource_id")
            if rid in anomaly_ids and rid in flagged_ids:
                return REMEDIATION_REWARD, "remediation_for_detected_anomaly"
        return 0.0, "no_change"
