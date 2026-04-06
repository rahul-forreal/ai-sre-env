from __future__ import annotations

import json
from typing import Any, Dict

import requests
import websocket


class OpenEnvHTTPClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")

    def reset(self, task_id: str, max_steps: int = 12) -> str:
        resp = requests.post(f"{self.base_url}/reset", json={"task_id": task_id, "max_steps": max_steps}, timeout=15)
        resp.raise_for_status()
        return resp.json()["session_id"]

    def step(self, session_id: str, action: Dict[str, Any]) -> Dict[str, Any]:
        resp = requests.post(f"{self.base_url}/step", params={"session_id": session_id}, json=action, timeout=15)
        resp.raise_for_status()
        return resp.json()

    def state(self, session_id: str) -> Dict[str, Any]:
        resp = requests.get(f"{self.base_url}/state", params={"session_id": session_id}, timeout=15)
        resp.raise_for_status()
        return resp.json()


class OpenEnvWSClient:
    def __init__(self, ws_url: str = "ws://localhost:8000/ws"):
        self.ws_url = ws_url
        self.ws: websocket.WebSocket | None = None

    def connect(self) -> None:
        self.ws = websocket.create_connection(self.ws_url, timeout=15)

    def close(self) -> None:
        if self.ws:
            self.ws.close()
            self.ws = None

    def reset(self, task_id: str, max_steps: int = 12) -> Dict[str, Any]:
        if not self.ws:
            raise RuntimeError("websocket not connected")
        self.ws.send(json.dumps({"op": "reset", "payload": {"task_id": task_id, "max_steps": max_steps}}))
        return json.loads(self.ws.recv())

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if not self.ws:
            raise RuntimeError("websocket not connected")
        self.ws.send(json.dumps({"op": "step", "payload": action}))
        return json.loads(self.ws.recv())

    def state(self) -> Dict[str, Any]:
        if not self.ws:
            raise RuntimeError("websocket not connected")
        self.ws.send(json.dumps({"op": "state"}))
        return json.loads(self.ws.recv())
