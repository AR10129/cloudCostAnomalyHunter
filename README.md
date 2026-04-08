---
title: CloudCostAnomalyHunter
sdk: docker
short_description: OpenEnv-style FinOps benchmark
tags:
  - openenv
  - finops
  - llm-eval
  - agent-benchmark
---

# Cloud Cost Anomaly Hunter

Cloud Cost Anomaly Hunter is an OpenEnv-style FinOps benchmark environment. It simulates NovaTech Inc., a multi-cloud company where an agent investigates cloud billing data, infrastructure metadata, and SaaS license usage to detect waste and recommend remediations.

## Environment Description

NovaTech runs workloads across AWS, GCP, and multiple SaaS tools. The agent acts as a FinOps analyst and must find hidden anomalies under step limits, then submit a final report scored by a deterministic grader.

## Observation Space

Observation is a typed structured payload represented by `Observation` in `env/models.py`.

- `step: int` current step index.
- `billing_summary: BillingSummary` aggregated cost statistics.
- `max_steps: int` step budget.
- `recent_query_results` / `recent_query_total` latest billing rows or `group_by` aggregates (page of 50) and the total match count.
- `infra_query_result` / `infra_query_results` latest single or filtered infra lookup.
- `saas_query_results` latest SaaS license lookup.
- `flagged_so_far: List[AnomalyFlag]` anomaly flags submitted so far.
- `last_action_error: Optional[str]` validation or lookup error for the previous action.
- `step_reward: float` dense incremental reward.
- `done: bool` episode completion flag.

Ground-truth labels are never part of the observation, `info`, `state()` or any HTTP response.

## Action Space

The environment supports seven function-call actions (schemas in `env/models.py`):

- `query_billing(filter?, group_by?, offset?)` filters billing rows by exact field matches plus `date_from`/`date_to`; `group_by` (`resource_id|service|region|date`) returns total/mean/max/max_date per group; results are paged 50 at a time.
- `query_infra(resource_id? | filter?)` retrieves one resource, or every resource matching `filter` (empty filter lists all).
- `query_saas(tool?)` retrieves SaaS license seat usage.
- `flag_anomaly(resource_id, anomaly_type, severity, reasoning, root_cause_category?)` logs an anomaly. One flag per resource.
- `recommend_action(resource_id, action_type_detail, estimated_saving_usd)` logs a remediation. One per resource.
- `write_note(content)` appends to the agent's notes (returned in `state()`).
- `submit_report(report?)` finalizes the episode. For Task 2, `report` carries `spike_start_date`, `service`, `root_cause_category`, `estimated_saving_usd`.

Canonical anomaly types: `zombie`, `cost_spike`, `overprovisioned_rds`, `unused_saas_seats`, `cross_region_waste` (common aliases such as `spike` are normalized). Malformed actions return an error in `info["error"]` / `last_action_error` with a small penalty; they never crash the server.

## Reward Function

Dense reward is implemented in `env/reward.py`.

- New (non-repeated) successful query: `+0.005`; repeated identical query: `0`.
- True positive flag: `+0.10 to +0.30` depending on task and severity weighting.
- False positive flag: `-0.05` each.
- Duplicate flag/recommendation or malformed action: `-0.02`.
- Root cause match (Task 2): `+0.10`.
- Saving estimate within 20% (Task 2): `+0.05`.
- Remediation for a detected anomaly (Task 3): `+0.02` each.
- Efficient querying (<15 queries at submit): `+0.05`.
- Step penalty after step 20: `-0.002` per extra step.

## Task Descriptions

### Task 1: Zombie Resource Detection (Easy)

Input: 90-day billing + infra snapshot. Objective: find 3 zombie resources: idle on CPU, traffic and IO **and** not accessed for over 30 days. Decoys include nightly batch boxes that look idle in the snapshot but were used in the last few days, and low-CPU instances still serving traffic.

### Task 2: Cost Spike Root-Cause Analysis (Medium)

Input: 180-day billing with one injected spike. Objective: detect spike date, service, root cause, and saving estimate. The saving label is the spend above the pre-spike baseline during the spike, computed from the generated data. Decoys: a one-day cost blip and organic cost growth on other resources.

### Task 3: Multi-Vector Anomaly Audit (Hard)

Input: 365-day billing + infra snapshot + SaaS licenses. Objective: identify and classify five anomaly types (severity-weighted, up to 0.90), then recommend remediations for detected anomalies (up to 0.10). Decoys: a recently used idle EC2, a low-CPU but cheap RDS, an S3 bucket with moderate egress, and a one-day cost blip.

### Seeds

The seed controls which resources are anomalous, resource IDs, spike start/length/size, which SaaS tool is over-licensed, and decoy placement. The same seed always produces the same episode; different seeds produce different labels, so answers cannot be memorized.

## Setup Instructions

### Local Python

```bash
pip install -r requirements.txt
```

### Docker Build

```bash
docker build -t cloud-cost-anomaly-hunter .
```

### Docker Run

```bash
docker run --rm -p 7860:7860 cloud-cost-anomaly-hunter
```

## Running the Inference Script

Submission entrypoint is `inference.py` at repo root.
This is the OpenEnv submission script expected by validators.

Required variables:

- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN`

Example:

```bash
export API_BASE_URL=https://your-openai-compatible-endpoint/v1
export MODEL_NAME=gpt-4o
export HF_TOKEN=your_token
python inference.py
```

The script emits structured stdout logs using `[START]`, `[STEP]`, and `[END]` records.

## Running the Baseline

`baseline/run_baseline.py` runs the rule-based `HeuristicAgent` (`baseline/heuristic.py`) through the public `reset`/`step` interface only. It never reads labels or environment internals, makes no API calls, and is also the fallback policy in `inference.py`.

```bash
python baseline/run_baseline.py
```

## Baseline Scores

Seeds 1-10, mean ± std (scores are clamped to the open interval (0, 1)):

| Task | Full-rule heuristic | Threshold-only heuristic | Max |
|---|---|---|---|
| Task 1: Zombie Detection | 0.999 ± 0.000 | 0.800 ± 0.000 | 0.999 |
| Task 2: Spike RCA | 0.999 ± 0.000 | 0.999 ± 0.000 | 0.999 |
| Task 3: Full Audit | 0.999 ± 0.000 | 0.950 ± 0.000 | 0.999 |

The full-rule heuristic encodes the exact anomaly definitions the generator uses, so it is an upper-bound reference, not a competitor. The threshold-only variant ignores how long a resource has been idle and is caught by the decoys. LLM results have not been measured yet.

## Contributing / Extending

- Add anomaly templates in `data/anomaly_templates.json`.
- Extend synthetic data logic in `env/data_generator.py`.
- Add a new grader in `tasks/` and wire it in `env/environment.py`.
- Add tests in `tests/` for determinism, reward density, and compliance.

## Pre-Submission Validator

Run:

```bash
python scripts/pre_submission_validate.py
```

This checks core submission prerequisites (metadata, inference entrypoint, tasks/graders, and Space endpoints).
