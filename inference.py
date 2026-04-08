from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from baseline.heuristic import HeuristicAgent
from env.environment import CloudCostEnv
from env.models import ANOMALY_TYPES, ROOT_CAUSES, SEVERITIES

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


_EPS = 1e-3


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    done_val = str(done).lower()
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_text = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_text}",
        flush=True,
    )


def _safe_action_text(action: Dict[str, Any]) -> str:
    return json.dumps(action, separators=(",", ":"), ensure_ascii=True)


_TASK_HINTS = {
    "task1_zombie": (
        "Find zombie EC2 resources: CPU < 2%, inbound_traffic_mb < 1, io_ops == 0, AND last_accessed "
        "more than 30 days before the end of billing_summary.date_range (recently used idle boxes are batch jobs, not zombies). "
        "List every resource at once with query_infra and an empty filter, "
        "then flag each zombie with anomaly_type='zombie' and call submit_report."
    ),
    "task2_spike_rca": (
        "Find the one resource with a sudden 3-5x cost spike. "
        "query_billing with group_by='resource_id' shows mean vs max cost per resource. "
        "Page through that resource's rows with filter={'resource_id': ...} and offset to find "
        "the first spike date. flag_anomaly it with anomaly_type='cost_spike' and root_cause_category "
        f"one of {list(ROOT_CAUSES)}. recommend_action with estimated_saving_usd = spend above the "
        "pre-spike daily baseline during the spike. Finish with submit_report and a report object: "
        "{spike_start_date, service, root_cause_category, estimated_saving_usd}."
    ),
    "task3_full_audit": (
        f"Audit for these anomaly types: {list(ANOMALY_TYPES)}. "
        "Use query_infra with an empty filter (all resources, including cross_region_egress_gb), "
        "query_saas (seat usage) and query_billing with group_by='resource_id' (spend spikes). "
        "Zombies must also be unused for 30+ days; overprovisioned RDS is low CPU AND high daily cost; "
        "a spike is a sustained multi-day jump, not a one-day blip. "
        "Flag each anomaly once with its exact anomaly_type, recommend_action for each flagged "
        "resource, then submit_report."
    ),
}

_ACTION_SCHEMAS = {
    "query_billing": {
        "filter": "dict: exact field matches, plus date_from/date_to (inclusive ISO dates)",
        "group_by": "optional: resource_id | service | region | date",
        "offset": "int, pages of 50",
    },
    "query_infra": {"resource_id": "optional str", "filter": "optional dict"},
    "query_saas": {"tool": "optional str"},
    "flag_anomaly": {
        "resource_id": "str",
        "anomaly_type": f"one of {list(ANOMALY_TYPES)}",
        "severity": f"one of {list(SEVERITIES)}",
        "reasoning": "str",
        "root_cause_category": "optional str",
    },
    "recommend_action": {"resource_id": "str", "action_type_detail": "str", "estimated_saving_usd": "float"},
    "write_note": {"content": "str"},
    "submit_report": {"report": "optional object (task 2 fields)"},
}


def _llm_action(
    client: Any,
    model_name: str,
    task_name: str,
    observation: Dict[str, Any],
    state_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    already_flagged = [f["resource_id"] for f in state_snapshot.get("flags", [])]
    prompt = {
        "task": task_name,
        "task_instructions": _TASK_HINTS.get(task_name, "Investigate and flag anomalies, then submit_report."),
        "action_schemas": _ACTION_SCHEMAS,
        "rules": [
            "Return exactly one JSON object with key action_type and its required fields.",
            f"Already flagged resource_ids (do not re-flag): {already_flagged}",
            "Repeated queries and duplicate flags earn nothing or a penalty.",
            "Use write_note to remember findings; notes are shown back to you every step.",
            "Call submit_report when you have found the anomalies or are running out of steps.",
        ],
        "observation": observation,
        "state": {
            "step": state_snapshot["step"],
            "max_steps": state_snapshot["max_steps"],
            "query_count": state_snapshot["query_count"],
            "flags_so_far": state_snapshot["flags"],
            "recommendations_so_far": state_snapshot["recommendations"],
            "notes": state_snapshot["agent_notes"],
        },
    }

    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        messages=[
            {"role": "system", "content": "You are a FinOps analyst agent. You output strict JSON only."},
            {"role": "user", "content": json.dumps(prompt)},
        ],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    action = json.loads(content)
    if not isinstance(action, dict) or "action_type" not in action:
        raise ValueError("Model output missing action_type")
    return action


def _is_fatal_api_error(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) in (401, 402, 403):
        return True
    return "depleted" in str(exc).lower()


def run_task(task_name: str, benchmark: str, client: Any, model_name: str) -> float:
    env = CloudCostEnv(task_name=task_name, seed=7)
    obs = env.reset(task_name=task_name, seed=7)
    # Fallback policy decides from observations only, never from hidden labels.
    fallback = HeuristicAgent(task_name)
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    done = False
    active_client = client  # set to None on unrecoverable API errors

    log_start(task=task_name, env=benchmark, model=model_name)

    try:
        for _ in range(env.max_steps):
            obs_dict = obs.model_dump()
            action: Dict[str, Any]
            if active_client is None:
                action = fallback.act(obs_dict)
            else:
                try:
                    action = _llm_action(
                        client=active_client,
                        model_name=model_name,
                        task_name=task_name,
                        observation=obs_dict,
                        state_snapshot=env.state(),
                    )
                    fallback._ingest(obs_dict)  # keep fallback memory current in case it takes over
                except Exception as exc:
                    if _is_fatal_api_error(exc):
                        active_client = None
                    action = fallback.act(obs_dict)

            obs, reward, done, info = env.step(action)
            rewards.append(float(reward))
            steps_taken = obs.step

            log_step(
                step=obs.step,
                action=_safe_action_text(action),
                reward=float(reward),
                done=bool(done),
                error=obs.last_action_error,
            )

            if done:
                score = float(info.get("final_score", 0.0))
                break

        if not done:
            obs, _, done, info = env.step({"action_type": "submit_report"})
            steps_taken = obs.step
            score = float(info.get("final_score", 0.0))

        score = min(1.0 - _EPS, max(_EPS, score))
        return score
    finally:
        log_end(success=done, steps=steps_taken, score=score, rewards=rewards)


def main() -> None:
    api_base_url = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
    model_name = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
    hf_token = os.getenv("HF_TOKEN")
    _local_image_name = os.getenv("LOCAL_IMAGE_NAME")
    benchmark = os.getenv("OPENENV_BENCHMARK", "cloud-cost-anomaly-hunter")

    client = None
    if OpenAI is not None and hf_token:
        client = OpenAI(base_url=api_base_url, api_key=hf_token)

    tasks = ["task1_zombie", "task2_spike_rca", "task3_full_audit"]
    results: List[Tuple[str, float]] = []
    for task_name in tasks:
        score = run_task(task_name=task_name, benchmark=benchmark, client=client, model_name=model_name)
        results.append((task_name, score))

    payload = {
        "scores": {name: score for name, score in results},
        "aggregate_mean": sum(score for _, score in results) / len(results),
        "model": model_name if client is not None else "heuristic-fallback",
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
