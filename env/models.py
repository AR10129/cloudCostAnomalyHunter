from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

# Canonical vocabularies shared by the prompt, the environment and the graders.
ANOMALY_TYPES = (
    "zombie",
    "cost_spike",
    "overprovisioned_rds",
    "unused_saas_seats",
    "cross_region_waste",
)
ROOT_CAUSES = ("misconfigured_autoscale", "invocation_storm", "egress_surge", "iops_burst")
SEVERITIES = ("critical", "high", "medium", "low")
GROUP_BY_FIELDS = ("resource_id", "service", "region", "date")

Severity = Literal["critical", "high", "medium", "low"]

QUERY_PAGE_SIZE = 50


class BillingSummary(BaseModel):
    total_cost_usd: float
    daily_avg_usd: float
    top_services: Dict[str, float]
    day_count: int
    date_range: List[str] = Field(default_factory=list)


class ResourceInfo(BaseModel):
    resource_id: str
    service: str
    region: str
    owner: str
    launched_at: str
    last_accessed: str
    utilization_cpu_pct: float = 0.0
    inbound_traffic_mb: float = 0.0
    io_ops: int = 0
    daily_cost: float = 0.0
    cross_region_egress_gb: float = 0.0


class SaasLicense(BaseModel):
    tool: str
    resource_id: str
    seats_purchased: int
    seats_active: int
    monthly_cost_usd: float


class AnomalyFlag(BaseModel):
    resource_id: str
    anomaly_type: str
    reasoning: str
    severity: Severity = "medium"
    root_cause_category: Optional[str] = None


class Recommendation(BaseModel):
    resource_id: str
    action_type: str
    estimated_saving_usd: float


class Observation(BaseModel):
    step: int
    max_steps: int = 40
    billing_summary: BillingSummary
    recent_query_results: Optional[List[Dict[str, Any]]] = None
    recent_query_total: Optional[int] = None
    infra_query_result: Optional[ResourceInfo] = None
    infra_query_results: Optional[List[ResourceInfo]] = None
    saas_query_results: Optional[List[SaasLicense]] = None
    flagged_so_far: List[AnomalyFlag] = Field(default_factory=list)
    last_action_error: Optional[str] = None
    step_reward: float = 0.0
    done: bool = False


# ---------------------------------------------------------------------------
# Actions. Unknown extra keys are ignored so that small LLM formatting slips
# do not invalidate an otherwise well-formed action.
# ---------------------------------------------------------------------------


class _ActionBase(BaseModel):
    model_config = ConfigDict(extra="ignore")


class QueryBilling(_ActionBase):
    """Filter billing rows.

    ``filter`` does exact matches on row fields, plus the special keys
    ``date_from`` / ``date_to`` (inclusive ISO dates). ``group_by`` returns
    per-group aggregates (total, mean, max, max_date, days) instead of rows.
    ``offset`` pages through results ``QUERY_PAGE_SIZE`` at a time.
    """

    action_type: Literal["query_billing"]
    filter: Dict[str, Any] = Field(default_factory=dict)
    group_by: Optional[Literal["resource_id", "service", "region", "date"]] = None
    offset: int = Field(default=0, ge=0)


class QueryInfra(_ActionBase):
    """Look up one resource by ``resource_id`` or list resources matching ``filter``."""

    action_type: Literal["query_infra"]
    resource_id: Optional[str] = None
    filter: Dict[str, Any] = Field(default_factory=dict)


class QuerySaas(_ActionBase):
    action_type: Literal["query_saas"]
    tool: Optional[str] = None


class FlagAnomaly(_ActionBase):
    action_type: Literal["flag_anomaly"]
    resource_id: str
    anomaly_type: str
    reasoning: str = ""
    severity: Severity = "medium"
    root_cause_category: Optional[str] = None
    # Task 2 report fields may also be supplied here.
    spike_start_date: Optional[str] = None
    service: Optional[str] = None


class RecommendAction(_ActionBase):
    action_type: Literal["recommend_action"]
    resource_id: str
    action_type_detail: str = "investigate"
    estimated_saving_usd: float = 0.0


class WriteNote(_ActionBase):
    action_type: Literal["write_note"]
    content: str


class FinalReport(_ActionBase):
    spike_start_date: Optional[str] = None
    service: Optional[str] = None
    root_cause_category: Optional[str] = None
    estimated_saving_usd: Optional[float] = None


class SubmitReport(_ActionBase):
    action_type: Literal["submit_report"]
    report: Optional[FinalReport] = None


Action = Union[QueryBilling, QueryInfra, QuerySaas, FlagAnomaly, RecommendAction, WriteNote, SubmitReport]

ACTION_TYPES = (
    "query_billing",
    "query_infra",
    "query_saas",
    "flag_anomaly",
    "recommend_action",
    "write_note",
    "submit_report",
)

_ANOMALY_ALIASES = {
    "spike": "cost_spike",
    "over_provisioned_rds": "overprovisioned_rds",
    "overprovisioned": "overprovisioned_rds",
    "cross_region_transfer": "cross_region_waste",
    "cross_region": "cross_region_waste",
    "unused_seats": "unused_saas_seats",
    "idle": "zombie",
}


def normalize_anomaly_type(value: str) -> str:
    key = value.strip().lower().replace("-", "_").replace(" ", "_")
    return _ANOMALY_ALIASES.get(key, key)
