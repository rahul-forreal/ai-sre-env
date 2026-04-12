from __future__ import annotations

import os
import uuid
from threading import Lock
from typing import Dict

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from models import Action, ResetRequest, SessionEnvelope, WSRequest
from server.environment import SREEnvironment


MAX_CONCURRENT_ENVS = int(os.getenv("MAX_CONCURRENT_ENVS", "256"))


class SessionManager:
    def __init__(self, limit: int):
        self.limit = limit
        self._sessions: Dict[str, SREEnvironment] = {}
        self._lock = Lock()

    def create(self, task_id: str, max_steps: int) -> str:
        with self._lock:
            if len(self._sessions) >= self.limit:
                raise RuntimeError("Max concurrent envs reached")
            sid = str(uuid.uuid4())
            self._sessions[sid] = SREEnvironment(task_id=task_id, max_steps=max_steps)
            return sid

    def get(self, sid: str) -> SREEnvironment:
        env = self._sessions.get(sid)
        if env is None:
            raise KeyError(sid)
        return env

    def delete(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)


sessions = SessionManager(limit=MAX_CONCURRENT_ENVS)
app = FastAPI(title="AI SRE OpenEnv", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "max_concurrent_envs": MAX_CONCURRENT_ENVS, "active_sessions": len(sessions._sessions)}


@app.post("/reset", response_model=SessionEnvelope)
def reset(req: ResetRequest) -> SessionEnvelope:
    try:
        sid = sessions.create(task_id=req.task_id, max_steps=req.max_steps)
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return SessionEnvelope(session_id=sid)


@app.post("/step")
def step(session_id: str, action: Action) -> dict:
    try:
        env = sessions.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc
    obs, reward, done, info = env.step(action)
    return {"observation": obs.model_dump(), "reward": reward, "done": done, "info": info.model_dump()}


@app.get("/state")
def state(session_id: str) -> dict:
    try:
        env = sessions.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc
    return env.state().model_dump()


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    env = SREEnvironment()
    try:
        while True:
            message = await websocket.receive_json()
            req = WSRequest.model_validate(message)
            payload = req.payload or {}
            if req.op == "reset":
                rr = ResetRequest.model_validate(payload)
                obs = env.reset(task_id=rr.task_id, max_steps=rr.max_steps)
                await websocket.send_json({"observation": obs.model_dump()})
            elif req.op == "step":
                action = Action.model_validate(payload)
                obs, reward, done, info = env.step(action)
                await websocket.send_json(
                    {
                        "observation": obs.model_dump(),
                        "reward": reward,
                        "done": done,
                        "info": info.model_dump(),
                    }
                )
            elif req.op == "state":
                await websocket.send_json({"state": env.state().model_dump()})
    except WebSocketDisconnect:
        return
