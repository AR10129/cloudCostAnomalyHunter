"""Reproducible heuristic baseline.

Runs ``HeuristicAgent`` through the public ``reset``/``step`` interface only.
It is not the official OpenEnv submission entrypoint (that is root-level
``inference.py``) and it makes no API calls.
"""

from __future__ import annotations

import json
import os
import sys
from statistics import mean
from typing import Any, Dict, Iterable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from baseline.heuristic import HeuristicAgent  # noqa: E402
from env.environment import TASK_NAMES, CloudCostEnv  # noqa: E402


def run_episode(task_name: str, seed: int = 7) -> float:
    env = CloudCostEnv(task_name=task_name, seed=seed)
    agent = HeuristicAgent(task_name)
    obs = env.reset(task_name=task_name, seed=seed)
    info: Dict[str, Any] = {}
    done = False
    while not done:
        obs, _, done, info = env.step(agent.act(obs.model_dump()))
    return float(info["final_score"])


def run_all(seeds: Iterable[int] = (7,)) -> Dict[str, Any]:
    seeds = list(seeds)
    scores = {task: mean(run_episode(task, s) for s in seeds) for task in TASK_NAMES}
    return {
        "agent": "heuristic",
        "seeds": seeds,
        "scores": scores,
        "aggregate_mean": mean(scores.values()),
    }


def main() -> None:
    report = run_all(seeds=range(1, 11))
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
