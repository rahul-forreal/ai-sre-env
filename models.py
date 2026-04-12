from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class ServiceName(str, Enum):
    auth = "auth"
    db = "db"
    api = "api"
    cache = "cache"


class ServiceHealth(str, Enum):
    healthy = "healthy"
    degraded = "degraded"
    down = "down"


class ActionType(str, Enum):
    restart_service = "restart_service"
    scale_service = "scale_service"
    query_logs = "query_logs"
    query_metrics = "query_metrics"
    rollback_service = "rollback_service"
    no_op = "no_op"


class Action(BaseModel):
    action_type: ActionType
    service_name: Optional[ServiceName] = None
    replicas: Optional[int] = Field(default=None, ge=1, le=20)
    log_filter: Optional[str] = None
    version: Optional[str] = None

    @model_validator(mode="after")
    def validate_action_payload(self) -> "Action":
        requires_service = {
            ActionType.restart_service,
            ActionType.scale_service,
            ActionType.query_logs,
            ActionType.query_metrics,
            ActionType.rollback_service,
        }
        if self.action_type in requires_service and self.service_name is None:
            raise ValueError(f"service_name is required for {self.action_type}")
        if self.action_type == ActionType.scale_service and self.replicas is None:
            raise ValueError("replicas is required for scale_service")
        if self.action_type != ActionType.scale_service and self.replicas is not None:
            raise ValueError("replicas is only valid for scale_service")
        if self.action_type != ActionType.query_logs and self.log_filter is not None:
            raise ValueError("log_filter is only valid for query_logs")
        if self.action_type != ActionType.rollback_service and self.version is not None:
            raise ValueError("version is only valid for rollback_service")
        return self


class ServiceMetrics(BaseModel):
    cpu_pct: float = Field(ge=0, le=100)
    memory_pct: float = Field(ge=0, le=100)
    latency_ms: float = Field(ge=0)
    error_rate_pct: float = Field(ge=0, le=100)
    replicas: int = Field(ge=1, le=20)


class Observation(BaseModel):
    episode_id: str
    task_id: Literal["easy_service_crash", "medium_memory_leak", "hard_cascading_failure"]
    step_count: int
    recent_logs: Dict[ServiceName, List[str]]
    metrics: Dict[ServiceName, ServiceMetrics]
    active_alerts: List[str]
    service_health: Dict[ServiceName, ServiceHealth]
    previous_actions: List[Action]


class HiddenTruth(BaseModel):
    root_cause: str
    expected_action_sequence: List[ActionType]


class State(BaseModel):
    episode_id: str
    task_id: Literal["easy_service_crash", "medium_memory_leak", "hard_cascading_failure"]
    step_count: int
    max_steps: int
    done: bool
    hidden_truth: HiddenTruth
    service_health: Dict[ServiceName, ServiceHealth]
    metrics: Dict[ServiceName, ServiceMetrics]
    actions_taken: List[Action]
    scored_root_cause_identified: bool


class StepInfo(BaseModel):
    recovered: bool
    root_cause_identified: bool
    metric_improvement: bool
    harmful_action: bool
    grader_score: float
    explanation: str


class StepResult(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: StepInfo


class ResetRequest(BaseModel):
    task_id: Literal["easy_service_crash", "medium_memory_leak", "hard_cascading_failure"] = "easy_service_crash"
    max_steps: int = Field(default=12, ge=3, le=64)


class SessionEnvelope(BaseModel):
    session_id: str


class WSRequest(BaseModel):
    op: Literal["reset", "step", "state"]
    payload: Optional[dict] = None
