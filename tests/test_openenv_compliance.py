import json

import app as server
from env.environment import CloudCostEnv


def test_reset_returns_observation() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    obs = env.reset()
    assert obs.step == 0
    assert obs.done is False


def test_step_signature_and_state_interface() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    obs, reward, done, info = env.step({"action_type": "query_billing", "filter": {"service": "EC2"}})
    assert isinstance(reward, float)
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    assert obs.step == 1
    assert "task" in env.state()


def test_submit_finishes_episode() -> None:
    env = CloudCostEnv(task_name="task1_zombie", seed=7)
    _, _, done, info = env.step({"action_type": "submit_report"})
    assert done is True
    assert "final_score" in info


def test_no_ground_truth_leaks_to_agent() -> None:
    for task in ("task1_zombie", "task2_spike_rca", "task3_full_audit"):
        env = CloudCostEnv(task_name=task, seed=7)
        assert "labels" not in env.state()
        obs, _, _, info = env.step({"action_type": "query_infra", "filter": {}})
        blob = json.dumps(obs.model_dump()) + json.dumps(info, default=str) + json.dumps(env.state(), default=str)
        assert "true_saving_usd" not in blob and "severity_weights" not in blob


def test_http_state_and_reset_do_not_expose_labels() -> None:
    body = server.reset(server.ResetRequest(session_id="t-leak", task_name="task3_full_audit"))
    assert "labels" not in body["state"]
    assert "labels" not in server.state("t-leak")


def test_http_bad_task_is_client_error_and_env_recovers() -> None:
    import pytest
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        server.reset(server.ResetRequest(session_id="t-bad", task_name="nope"))
    assert exc.value.status_code == 400
    server.reset(server.ResetRequest(session_id="t-bad"))  # still usable


def test_malformed_actions_return_errors_not_exceptions() -> None:
    env = CloudCostEnv(task_name="task2_spike_rca", seed=7)
    for bad in (
        {"action_type": "flag_anomaly", "resource_id": "a", "anomaly_type": "x", "severity": "High"},
        {"action_type": "recommend_action", "resource_id": "a", "estimated_saving_usd": "lots"},
        {"action_type": "teleport"},
        {},
    ):
        obs, reward, done, info = env.step(bad)
        assert "invalid_action" in info["error"]
        assert obs.last_action_error
        assert reward < 0
        assert done is False
