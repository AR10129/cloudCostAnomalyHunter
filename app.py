from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from env.environment import CloudCostEnv

app = FastAPI(title="Cloud Cost Anomaly Hunter", version="1.0.0")
_SESSIONS: Dict[str, CloudCostEnv] = {}
_LOCK = threading.Lock()


def _get_or_create_env(session_id: str) -> CloudCostEnv:
    with _LOCK:
        if session_id not in _SESSIONS:
            _SESSIONS[session_id] = CloudCostEnv(task_name="task1_zombie", seed=7)
        return _SESSIONS[session_id]


class ResetRequest(BaseModel):
    msg: Optional[str] = None
    session_id: Optional[str] = None
    task_name: Optional[str] = None
    seed: Optional[int] = None


class StepRequest(BaseModel):
    session_id: Optional[str] = None
    action: Dict[str, Any]


@app.get("/")
def root() -> Dict[str, Any]:
    return {"status": "ok", "name": "cloud-cost-anomaly-hunter"}


@app.post("/reset")
def reset(req: Optional[ResetRequest] = None) -> Dict[str, Any]:
    req = req or ResetRequest()
    session_id = req.session_id or "default"
    env = _get_or_create_env(session_id)
    try:
        obs = env.reset(task_name=req.task_name, seed=req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"session_id": session_id, "observation": obs.model_dump(), "state": env.state()}


@app.post("/step")
def step(req: StepRequest) -> Dict[str, Any]:
    session_id = req.session_id or "default"
    env = _get_or_create_env(session_id)
    obs, reward, done, info = env.step(req.action)
    return {
        "session_id": session_id,
        "observation": obs.model_dump(),
        "reward": reward,
        "done": done,
        "info": info,
    }


@app.get("/state")
def state(session_id: str = "default") -> Dict[str, Any]:
    env = _get_or_create_env(session_id)
    return env.state()


@app.get("/debug/env")
def debug_env() -> Dict[str, Any]:
    return {
        "has_api_base_url": bool(os.getenv("API_BASE_URL")),
        "has_model_name": bool(os.getenv("MODEL_NAME")),
        "has_hf_token": bool(os.getenv("HF_TOKEN")),
    }
