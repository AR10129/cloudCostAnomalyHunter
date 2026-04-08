from __future__ import annotations

import json
from typing import Annotated, Any, Dict, List, Optional, Tuple

from pydantic import Field, TypeAdapter, ValidationError

from tasks import task1_zombie, task2_spike_rca, task3_full_audit

from .data_generator import generate_task1, generate_task2, generate_task3
from .models import (
    QUERY_PAGE_SIZE,
    Action,
    AnomalyFlag,
    BillingSummary,
    FlagAnomaly,
    Observation,
    QueryBilling,
    QueryInfra,
    QuerySaas,
    RecommendAction,
    Recommendation,
    ResourceInfo,
    SaasLicense,
    SubmitReport,
    WriteNote,
    normalize_anomaly_type,
)
from .reward import RewardCalculator

_GENERATORS = {
    "task1_zombie": generate_task1,
    "task2_spike_rca": generate_task2,
    "task3_full_audit": generate_task3,
}
_GRADERS = {
    "task1_zombie": task1_zombie.grade,
    "task2_spike_rca": task2_spike_rca.grade,
    "task3_full_audit": task3_full_audit.grade,
}
TASK_NAMES = tuple(_GENERATORS)

_ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Annotated[Action, Field(discriminator="action_type")])


class CloudCostEnv:
    """OpenEnv-style FinOps environment for cloud cost anomaly hunting.

    Ground-truth labels never leave the environment through ``reset``, ``step``
    or ``state``. Graders and tests read them via ``ground_truth()``, which is
    not exposed over HTTP.
    """

    def __init__(self, task_name: str = "task1_zombie", seed: int = 7, max_steps: int = 40) -> None:
        self.task_name = task_name
        self.seed = seed
        self.max_steps = max_steps
        self.rewarder = RewardCalculator()
        self._state: Dict[str, Any] = {}
        self.reset(task_name=task_name, seed=seed)

    # ------------------------------------------------------------------ API

    def reset(self, task_name: Optional[str] = None, seed: Optional[int] = None) -> Observation:
        new_task = task_name if task_name is not None else self.task_name
        if new_task not in _GENERATORS:
            raise ValueError(f"Unknown task: {new_task}. Expected one of {list(TASK_NAMES)}")
        self.task_name = new_task
        if seed is not None:
            self.seed = seed

        task_data = _GENERATORS[self.task_name](seed=self.seed)
        self._state = {
            "task": task_data["task"],
            "billing_rows": task_data["billing"],
            "infra_snapshot": task_data["infra_snapshot"],
            "saas_licenses": task_data["saas_licenses"],
            "labels": task_data["labels"],
            "agent_notes": [],
            "flags": [],
            "recommendations": [],
            "query_count": 0,
            "seen_queries": set(),
            "step": 0,
            "done": False,
            "last_query_results": None,
            "last_query_total": None,
            "last_infra_result": None,
            "last_infra_results": None,
            "last_saas_results": None,
            "last_action_error": None,
            "report": {},
            "submission": {},
            "cumulative_reward": 0.0,
        }
        self._summary = self._billing_summary()
        self.rewarder = RewardCalculator()
        return self._make_observation(step_reward=0.0)

    def state(self) -> Dict[str, Any]:
        """Agent-visible episode state. Contains no ground truth."""
        return {
            "task": self._state["task"],
            "step": self._state["step"],
            "max_steps": self.max_steps,
            "done": self._state["done"],
            "query_count": self._state["query_count"],
            "flags": self._state["flags"],
            "recommendations": self._state["recommendations"],
            "agent_notes": self._state["agent_notes"],
            "report": self._state["report"],
            "cumulative_reward": self._state["cumulative_reward"],
        }

    def ground_truth(self) -> Dict[str, Any]:
        """Hidden labels. For graders and tests only; never give this to an agent."""
        return self._state["labels"]

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        if self._state["done"]:
            return self._make_observation(step_reward=0.0), 0.0, True, {"reason": "episode_done"}

        self._state["step"] += 1
        self._state["last_action_error"] = None
        info: Dict[str, Any]

        try:
            parsed = _ACTION_ADAPTER.validate_python(action)
        except ValidationError as exc:
            parsed = None
            info = {"error": f"invalid_action: {_short_validation_error(exc)}"}

        if parsed is not None:
            info = self._dispatch(parsed)

        self._state["last_action_error"] = info.get("error")

        if self._state["step"] >= self.max_steps and not self._state["done"]:
            self._state["done"] = True
            self._state["submission"] = self._build_submission()

        reward, reason = self.rewarder.evaluate(
            task_name=self._state["task"],
            action_type=parsed.action_type if parsed is not None else "invalid",
            state=self._state,
            info=info,
        )
        self._state["cumulative_reward"] += reward
        info["reward_reason"] = reason

        if self._state["done"] and "final_score" not in info:
            info["final_score"] = self._grade_submission(self._state["submission"])

        return self._make_observation(step_reward=reward), reward, self._state["done"], info

    # ------------------------------------------------------------- dispatch

    def _dispatch(self, action: Action) -> Dict[str, Any]:
        if isinstance(action, QueryBilling):
            return self._query_billing(action)
        if isinstance(action, QueryInfra):
            return self._query_infra(action)
        if isinstance(action, QuerySaas):
            return self._query_saas(action)
        if isinstance(action, FlagAnomaly):
            return self._flag_anomaly(action)
        if isinstance(action, RecommendAction):
            return self._recommend_action(action)
        if isinstance(action, WriteNote):
            self._state["agent_notes"].append(action.content)
            return {"ok": True}
        if isinstance(action, SubmitReport):
            return self._submit_report(action)
        return {"error": "unknown_action"}  # pragma: no cover

    def _register_query(self, action: Any) -> bool:
        """Count a query; return True if an identical query was already made."""
        self._state["query_count"] += 1
        key = json.dumps(action.model_dump(), sort_keys=True, default=str)
        repeated = key in self._state["seen_queries"]
        self._state["seen_queries"].add(key)
        return repeated

    def _query_billing(self, action: QueryBilling) -> Dict[str, Any]:
        repeated = self._register_query(action)
        filters = dict(action.filter)
        date_from = filters.pop("date_from", None)
        date_to = filters.pop("date_to", None)

        rows = self._state["billing_rows"]
        if date_from:
            rows = [r for r in rows if r["date"] >= str(date_from)]
        if date_to:
            rows = [r for r in rows if r["date"] <= str(date_to)]
        for key, value in filters.items():
            rows = [r for r in rows if r.get(key) == value]

        results: List[Dict[str, Any]] = _aggregate(rows, action.group_by) if action.group_by else rows
        page = results[action.offset : action.offset + QUERY_PAGE_SIZE]

        self._state["last_query_results"] = page
        self._state["last_query_total"] = len(results)
        return {"rows": page, "count": len(results), "offset": action.offset, "repeated": repeated}

    def _query_infra(self, action: QueryInfra) -> Dict[str, Any]:
        repeated = self._register_query(action)
        snapshot = self._state["infra_snapshot"]
        if action.resource_id:
            match = next((r for r in snapshot if r["resource_id"] == action.resource_id), None)
            self._state["last_infra_result"] = match
            if match is None:
                return {"resource": None, "error": "resource_not_found", "repeated": repeated}
            return {"resource": match, "repeated": repeated}

        matches = [r for r in snapshot if all(r.get(k) == v for k, v in action.filter.items())]
        page = matches[:QUERY_PAGE_SIZE]
        self._state["last_infra_results"] = page
        return {"resources": page, "count": len(matches), "repeated": repeated}

    def _query_saas(self, action: QuerySaas) -> Dict[str, Any]:
        repeated = self._register_query(action)
        licenses = self._state["saas_licenses"]
        if action.tool:
            licenses = [s for s in licenses if s["tool"].lower() == action.tool.lower()]
        self._state["last_saas_results"] = licenses
        return {"licenses": licenses, "count": len(licenses), "repeated": repeated}

    def _flag_anomaly(self, action: FlagAnomaly) -> Dict[str, Any]:
        if any(f["resource_id"] == action.resource_id for f in self._state["flags"]):
            return {"error": "duplicate_flag", "duplicate": True}

        flag = AnomalyFlag(
            resource_id=action.resource_id,
            anomaly_type=normalize_anomaly_type(action.anomaly_type),
            severity=action.severity,
            reasoning=action.reasoning,
            root_cause_category=action.root_cause_category,
        )
        self._state["flags"].append(flag.model_dump())

        report = self._state["report"]
        if action.spike_start_date:
            report["spike_start_date"] = action.spike_start_date
        if action.service:
            report["service"] = action.service
        if action.root_cause_category:
            report["root_cause_category"] = action.root_cause_category

        return {"flag": flag.model_dump()}

    def _recommend_action(self, action: RecommendAction) -> Dict[str, Any]:
        if any(r["resource_id"] == action.resource_id for r in self._state["recommendations"]):
            return {"error": "duplicate_recommendation", "duplicate": True}

        rec = Recommendation(
            resource_id=action.resource_id,
            action_type=action.action_type_detail,
            estimated_saving_usd=action.estimated_saving_usd,
        )
        self._state["recommendations"].append(rec.model_dump())
        self._state["report"]["estimated_saving_usd"] = rec.estimated_saving_usd
        return {"recommendation": rec.model_dump()}

    def _submit_report(self, action: SubmitReport) -> Dict[str, Any]:
        if action.report is not None:
            self._state["report"].update(action.report.model_dump(exclude_none=True))
        self._state["submission"] = self._build_submission()
        self._state["done"] = True
        return {"final_score": self._grade_submission(self._state["submission"])}

    # -------------------------------------------------------------- helpers

    def _build_submission(self) -> Dict[str, Any]:
        return {
            "flags": list(self._state["flags"]),
            "recommendations": list(self._state["recommendations"]),
            "report": dict(self._state["report"]),
        }

    def _grade_submission(self, submission: Dict[str, Any]) -> float:
        return _GRADERS[self._state["task"]](submission, self._state["labels"])

    def _billing_summary(self) -> BillingSummary:
        rows = self._state["billing_rows"]
        service_totals: Dict[str, float] = {}
        date_totals: Dict[str, float] = {}
        for row in rows:
            cost = float(row["cost_usd"])
            service_totals[row["service"]] = service_totals.get(row["service"], 0.0) + cost
            date_totals[row["date"]] = date_totals.get(row["date"], 0.0) + cost

        total = sum(date_totals.values())
        day_count = len(date_totals) or 1
        top_services = dict(sorted(service_totals.items(), key=lambda x: x[1], reverse=True)[:3])
        dates = sorted(date_totals)
        return BillingSummary(
            total_cost_usd=round(total, 2),
            daily_avg_usd=round(total / day_count, 2),
            top_services={k: round(v, 2) for k, v in top_services.items()},
            day_count=day_count,
            date_range=[dates[0], dates[-1]] if dates else [],
        )

    def _make_observation(self, step_reward: float) -> Observation:
        infra_result = self._state.get("last_infra_result")
        infra_results = self._state.get("last_infra_results")
        saas_results = self._state.get("last_saas_results")
        return Observation(
            step=self._state["step"],
            max_steps=self.max_steps,
            billing_summary=self._summary,
            recent_query_results=self._state.get("last_query_results"),
            recent_query_total=self._state.get("last_query_total"),
            infra_query_result=ResourceInfo(**infra_result) if infra_result else None,
            infra_query_results=[ResourceInfo(**r) for r in infra_results] if infra_results is not None else None,
            saas_query_results=[SaasLicense(**s) for s in saas_results] if saas_results is not None else None,
            flagged_so_far=[AnomalyFlag(**f) for f in self._state["flags"]],
            last_action_error=self._state.get("last_action_error"),
            step_reward=step_reward,
            done=self._state["done"],
        )


def _aggregate(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row)

    out = []
    for group_key in sorted(groups):
        items = groups[group_key]
        costs = [float(r["cost_usd"]) for r in items]
        peak = max(items, key=lambda r: r["cost_usd"])
        out.append(
            {
                key: group_key,
                "total_cost_usd": round(sum(costs), 2),
                "mean_cost_usd": round(sum(costs) / len(costs), 2),
                "max_cost_usd": round(max(costs), 2),
                "max_date": peak["date"],
                "rows": len(items),
            }
        )
    return out


def _short_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:3]:
        loc = ".".join(str(p) for p in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg')}")
    return "; ".join(parts)
