import random

from baseline.heuristic import HeuristicAgent
from env.environment import TASK_NAMES, CloudCostEnv


def test_dense_reward_signal_on_exploration() -> None:
    rng = random.Random(0)
    env = CloudCostEnv(task_name="task3_full_audit", seed=7)
    resource_ids = [r["resource_id"] for r in env._state["infra_snapshot"]]
    non_zero = 0
    for rid in rng.sample(resource_ids, 20):
        _, reward, _, _ = env.step({"action_type": "query_infra", "resource_id": rid})
        non_zero += reward != 0.0
    assert non_zero == 20


def test_reflagging_cannot_be_farmed() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    rid = env.ground_truth()["zombies"][0]
    flag = {"action_type": "flag_anomaly", "resource_id": rid, "anomaly_type": "zombie",
            "severity": "critical", "reasoning": "idle"}
    first = env.step(flag)[1]
    repeats = [env.step(flag)[1] for _ in range(10)]
    assert first > 0
    assert all(r < 0 for r in repeats)
    assert len(env.state()["flags"]) == 1


def test_repeated_queries_earn_nothing() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    q = {"action_type": "query_billing", "filter": {"service": "EC2"}}
    assert env.step(q)[1] > 0
    assert all(env.step(q)[1] == 0.0 for _ in range(5))


def test_flag_everything_scores_near_zero() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    for r in env._state["infra_snapshot"]:
        env.step({"action_type": "flag_anomaly", "resource_id": r["resource_id"], "anomaly_type": "zombie", "reasoning": ""})
    _, _, _, info = env.step({"action_type": "submit_report"})
    assert info["final_score"] < 0.01


def test_heuristic_solves_tasks_through_public_interface_only() -> None:
    for task in TASK_NAMES:
        for seed in (1, 3, 42):
            env = CloudCostEnv(task_name=task, seed=seed)
            agent = HeuristicAgent(task)
            obs, done, info = env.reset(), False, {}
            while not done:
                obs, _, done, info = env.step(agent.act(obs.model_dump()))
            assert info["final_score"] > 0.95, (task, seed)


class _ThresholdOnlyAgent(HeuristicAgent):
    """Ignores how long a resource has been idle, so it falls for batch-job decoys."""

    def _ingest(self, obs):
        super()._ingest(obs)
        self.as_of = None


def test_threshold_only_agent_is_penalized_by_decoys() -> None:
    for seed in (1, 2, 3):
        env = CloudCostEnv(task_name="task1_zombie", seed=seed)
        agent = _ThresholdOnlyAgent("task1_zombie")
        obs, done, info = env.reset(), False, {}
        while not done:
            obs, _, done, info = env.step(agent.act(obs.model_dump()))
        assert info["final_score"] < 0.9, seed
