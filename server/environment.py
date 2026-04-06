from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass
from typing import Dict, List, Tuple

from models import (
    Action,
    ActionType,
    HiddenTruth,
    Observation,
    ServiceHealth,
    ServiceMetrics,
    ServiceName,
    State,
    StepInfo,
    StepResult,
)


@dataclass(frozen=True)
class TaskDefinition:
    task_id: str
    root_cause: str
    expected_actions: List[ActionType]
    initial_health: Dict[ServiceName, ServiceHealth]
    initial_metrics: Dict[ServiceName, ServiceMetrics]
    initial_alerts: List[str]
    logs: Dict[ServiceName, List[str]]


def _mk_metrics(cpu: float, mem: float, lat: float, err: float, replicas: int = 1) -> ServiceMetrics:
    return ServiceMetrics(cpu_pct=cpu, memory_pct=mem, latency_ms=lat, error_rate_pct=err, replicas=replicas)


TASKS: Dict[str, TaskDefinition] = {
    "easy_service_crash": TaskDefinition(
        task_id="easy_service_crash",
        root_cause="auth process crashed after config reload",
        expected_actions=[ActionType.query_logs, ActionType.restart_service],
        initial_health={
            ServiceName.auth: ServiceHealth.down,
            ServiceName.db: ServiceHealth.healthy,
            ServiceName.api: ServiceHealth.degraded,
            ServiceName.cache: ServiceHealth.healthy,
        },
        initial_metrics={
            ServiceName.auth: _mk_metrics(0, 0, 0, 100),
            ServiceName.db: _mk_metrics(47, 52, 24, 1),
            ServiceName.api: _mk_metrics(81, 60, 420, 18),
            ServiceName.cache: _mk_metrics(35, 41, 8, 0),
        },
        initial_alerts=["AUTH_DOWN", "API_5XX_HIGH", "API_LATENCY_HIGH"],
        logs={
            ServiceName.auth: [
                "ERROR auth: process exited with signal=11",
                "WARN auth: config checksum mismatch detected",
                "INFO auth: liveness probe failed",
            ],
            ServiceName.api: [
                "ERROR api: upstream auth unavailable",
                "WARN api: login requests timing out",
            ],
            ServiceName.db: ["INFO db: healthy"],
            ServiceName.cache: ["INFO cache: healthy"],
        },
    ),
    "medium_memory_leak": TaskDefinition(
        task_id="medium_memory_leak",
        root_cause="api v2.3 memory leak causes saturation",
        expected_actions=[ActionType.query_metrics, ActionType.scale_service],
        initial_health={
            ServiceName.auth: ServiceHealth.healthy,
            ServiceName.db: ServiceHealth.degraded,
            ServiceName.api: ServiceHealth.degraded,
            ServiceName.cache: ServiceHealth.healthy,
        },
        initial_metrics={
            ServiceName.auth: _mk_metrics(52, 46, 34, 1),
            ServiceName.db: _mk_metrics(76, 79, 115, 8),
            ServiceName.api: _mk_metrics(91, 96, 540, 23, replicas=1),
            ServiceName.cache: _mk_metrics(41, 44, 11, 1),
        },
        initial_alerts=["API_MEMORY_HIGH", "API_LATENCY_HIGH", "DB_CONN_POOL_PRESSURE"],
        logs={
            ServiceName.api: [
                "WARN api: rss_memory_mb=3584 growth_rate=+220mb/min",
                "ERROR api: oom prevention throttling engaged",
                "INFO api: deployment=2.3.0",
            ],
            ServiceName.db: ["WARN db: connection queue depth elevated from api"],
            ServiceName.auth: ["INFO auth: healthy"],
            ServiceName.cache: ["INFO cache: healthy"],
        },
    ),
    "hard_cascading_failure": TaskDefinition(
        task_id="hard_cascading_failure",
        root_cause="db overload from bad api release causes cascade",
        expected_actions=[
            ActionType.query_metrics,
            ActionType.rollback_service,
            ActionType.scale_service,
            ActionType.restart_service,
        ],
        initial_health={
            ServiceName.auth: ServiceHealth.degraded,
            ServiceName.db: ServiceHealth.degraded,
            ServiceName.api: ServiceHealth.degraded,
            ServiceName.cache: ServiceHealth.degraded,
        },
        initial_metrics={
            ServiceName.auth: _mk_metrics(79, 70, 280, 12),
            ServiceName.db: _mk_metrics(99, 91, 860, 34),
            ServiceName.api: _mk_metrics(95, 82, 740, 27, replicas=2),
            ServiceName.cache: _mk_metrics(88, 85, 170, 15),
        },
        initial_alerts=["DB_CPU_CRITICAL", "DB_LATENCY_CRITICAL", "GLOBAL_5XX_HIGH"],
        logs={
            ServiceName.api: [
                "ERROR api: query fanout exceeded safeguard limit",
                "WARN api: release=3.4.1 regression suspected",
                "INFO api: retry storm detected",
            ],
            ServiceName.db: [
                "ERROR db: lock wait timeout exceeded",
                "WARN db: cpu saturation sustained > 95%",
            ],
            ServiceName.cache: ["WARN cache: eviction storm from fallback traffic"],
            ServiceName.auth: ["ERROR auth: token validation latency from db exceeded SLO"],
        },
    ),
}


class SREEnvironment:
    def __init__(self, task_id: str = "easy_service_crash", max_steps: int = 12):
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id={task_id}")
        self.task_id = task_id
        self.max_steps = max_steps
        self.episode_id = ""
        self.step_count = 0
        self.done = False
        self.scored_root_cause_identified = False
        self.actions_taken: List[Action] = []
        self.active_alerts: List[str] = []
        self.health: Dict[ServiceName, ServiceHealth] = {}
        self.metrics: Dict[ServiceName, ServiceMetrics] = {}
        self.logs: Dict[ServiceName, List[str]] = {}
        self.reset(task_id=task_id, max_steps=max_steps)

    def reset(self, task_id: str | None = None, max_steps: int | None = None) -> Observation:
        if task_id is not None:
            self.task_id = task_id
        if max_steps is not None:
            self.max_steps = max_steps
        task = TASKS[self.task_id]

        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.done = False
        self.scored_root_cause_identified = False
        self.actions_taken = []
        self.active_alerts = list(task.initial_alerts)
        self.health = copy.deepcopy(task.initial_health)
        self.metrics = copy.deepcopy(task.initial_metrics)
        self.logs = copy.deepcopy(task.logs)
        return self._observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, StepInfo]:
        if self.done:
            info = StepInfo(
                recovered=self._is_recovered(),
                root_cause_identified=self.scored_root_cause_identified,
                metric_improvement=False,
                harmful_action=False,
                grader_score=self.grade(),
                explanation="Episode already done; call reset().",
            )
            return self._observation(), 0.0, self.done, info

        prev_severity = self._severity_score()
        self.step_count += 1
        self.actions_taken.append(action)

        reward = -0.1
        harmful_action = False
        metric_improvement = False
        explanation_bits = []

        if self._identified_root_cause_with_action(action) and not self.scored_root_cause_identified:
            self.scored_root_cause_identified = True
            reward += 0.2
            explanation_bits.append("Root cause evidence identified")

        action_reward_delta, harmful_action, details = self._apply_action(action)
        reward += action_reward_delta
        if details:
            explanation_bits.append(details)

        self._advance_system_dynamics()

        new_severity = self._severity_score()
        if new_severity < prev_severity:
            metric_improvement = True
            reward += 0.3
            explanation_bits.append("System metrics improved")

        if self._is_recovered():
            reward += 1.0
            self.done = True
            explanation_bits.append("System fully recovered")

        if self.step_count >= self.max_steps:
            self.done = True
            explanation_bits.append("Max steps reached")

        if len(self.actions_taken) >= 4 and len({a.model_dump_json() for a in self.actions_taken[-4:]}) == 1:
            reward -= 0.2
            explanation_bits.append("Repeated identical actions loop penalty")

        info = StepInfo(
            recovered=self._is_recovered(),
            root_cause_identified=self.scored_root_cause_identified,
            metric_improvement=metric_improvement,
            harmful_action=harmful_action,
            grader_score=self.grade(),
            explanation="; ".join(explanation_bits) if explanation_bits else "Action processed",
        )

        return self._observation(), round(reward, 4), self.done, info

    def state(self) -> State:
        task = TASKS[self.task_id]
        return State(
            episode_id=self.episode_id,
            task_id=self.task_id,
            step_count=self.step_count,
            max_steps=self.max_steps,
            done=self.done,
            hidden_truth=HiddenTruth(root_cause=task.root_cause, expected_action_sequence=task.expected_actions),
            service_health=copy.deepcopy(self.health),
            metrics=copy.deepcopy(self.metrics),
            actions_taken=list(self.actions_taken),
            scored_root_cause_identified=self.scored_root_cause_identified,
        )

    def grade(self) -> float:
        task = TASKS[self.task_id]
        seq_match = 0
        expected = task.expected_actions
        observed = [a.action_type for a in self.actions_taken]
        for i, exp in enumerate(expected):
            if i < len(observed) and observed[i] == exp:
                seq_match += 1

        root_score = 0.25 if self.scored_root_cause_identified else 0.0
        sequence_score = 0.35 * (seq_match / len(expected))
        recovery_score = 0.3 if self._is_recovered() else 0.0
        efficiency = 0.0
        if self.actions_taken:
            efficiency = max(0.0, 0.1 * (1 - (len(self.actions_taken) - len(expected)) / max(self.max_steps, 1)))

        return round(min(1.0, root_score + sequence_score + recovery_score + efficiency), 4)

    def _observation(self) -> Observation:
        return Observation(
            episode_id=self.episode_id,
            task_id=self.task_id,
            step_count=self.step_count,
            recent_logs=copy.deepcopy(self.logs),
            metrics=copy.deepcopy(self.metrics),
            active_alerts=list(self.active_alerts),
            service_health=copy.deepcopy(self.health),
            previous_actions=list(self.actions_taken[-10:]),
        )

    def _identified_root_cause_with_action(self, action: Action) -> bool:
        if self.task_id == "easy_service_crash":
            return action.action_type == ActionType.query_logs and action.service_name == ServiceName.auth
        if self.task_id == "medium_memory_leak":
            return action.action_type == ActionType.query_metrics and action.service_name == ServiceName.api
        if self.task_id == "hard_cascading_failure":
            return action.action_type == ActionType.query_metrics and action.service_name == ServiceName.db
        return False

    def _apply_action(self, action: Action) -> Tuple[float, bool, str]:
        harmful = False
        if action.action_type == ActionType.no_op:
            return -0.2, False, "No-op during incident"

        if action.action_type == ActionType.query_logs:
            return 0.0, False, f"Queried logs for {action.service_name.value}"

        if action.action_type == ActionType.query_metrics:
            return 0.0, False, f"Queried metrics for {action.service_name.value}"

        if action.action_type == ActionType.restart_service:
            if action.service_name == ServiceName.auth and self.task_id in {"easy_service_crash", "hard_cascading_failure"}:
                self.health[ServiceName.auth] = ServiceHealth.healthy
                m = self.metrics[ServiceName.auth]
                self.metrics[ServiceName.auth] = m.model_copy(update={"latency_ms": max(25, m.latency_ms * 0.35), "error_rate_pct": 1.0})
                self.active_alerts = [a for a in self.active_alerts if a != "AUTH_DOWN"]
                return 0.2, False, "Restart fixed auth service"
            harmful = True
            return -0.3, harmful, f"Restarting {action.service_name.value} caused disruption"

        if action.action_type == ActionType.scale_service:
            svc = action.service_name
            current = self.metrics[svc]
            if action.replicas is None:
                return -0.2, False, "Invalid scale payload"

            delta = action.replicas - current.replicas
            self.metrics[svc] = current.model_copy(update={"replicas": action.replicas})
            if self.task_id == "medium_memory_leak" and svc == ServiceName.api and action.replicas >= 3:
                self.metrics[ServiceName.api] = self.metrics[ServiceName.api].model_copy(
                    update={"cpu_pct": 55, "memory_pct": 58, "latency_ms": 140, "error_rate_pct": 3}
                )
                self.metrics[ServiceName.db] = self.metrics[ServiceName.db].model_copy(
                    update={"cpu_pct": 58, "memory_pct": 62, "latency_ms": 58, "error_rate_pct": 2}
                )
                self.health[ServiceName.api] = ServiceHealth.healthy
                self.health[ServiceName.db] = ServiceHealth.healthy
                self.active_alerts = [a for a in self.active_alerts if not a.startswith("API_") and a != "DB_CONN_POOL_PRESSURE"]
                return 0.25, False, "Scaled api to absorb memory pressure"
            if self.task_id == "hard_cascading_failure" and svc == ServiceName.db and action.replicas >= 3:
                self.metrics[ServiceName.db] = self.metrics[ServiceName.db].model_copy(
                    update={"cpu_pct": 64, "memory_pct": 71, "latency_ms": 180, "error_rate_pct": 7}
                )
                self.health[ServiceName.db] = ServiceHealth.healthy
                self.active_alerts = [a for a in self.active_alerts if not a.startswith("DB_")]
                return 0.25, False, "Scaled db replicas to handle overload"
            if delta > 0:
                return 0.05, False, f"Scaled {svc.value} from {current.replicas} to {action.replicas}"
            harmful = True
            return -0.3, harmful, "Downscaling during outage worsened reliability"

        if action.action_type == ActionType.rollback_service:
            if self.task_id == "hard_cascading_failure" and action.service_name == ServiceName.api and action.version == "3.4.0":
                self.logs[ServiceName.api].append("INFO api: rollback to 3.4.0 completed")
                self.metrics[ServiceName.api] = self.metrics[ServiceName.api].model_copy(
                    update={"cpu_pct": 61, "memory_pct": 63, "latency_ms": 220, "error_rate_pct": 8}
                )
                self.health[ServiceName.api] = ServiceHealth.healthy
                return 0.25, False, "Rolled back faulty api release"
            harmful = True
            return -0.3, harmful, "Rollback target invalid or unnecessary"

        return -0.2, False, "Unknown action handling path"

    def _advance_system_dynamics(self) -> None:
        if self.task_id == "easy_service_crash" and self.health[ServiceName.auth] == ServiceHealth.healthy:
            self.metrics[ServiceName.api] = self.metrics[ServiceName.api].model_copy(
                update={"cpu_pct": 57, "latency_ms": 75, "error_rate_pct": 2}
            )
            self.health[ServiceName.api] = ServiceHealth.healthy
            self.active_alerts = [a for a in self.active_alerts if a not in {"API_5XX_HIGH", "API_LATENCY_HIGH"}]

        if self.task_id == "medium_memory_leak" and self.health[ServiceName.api] != ServiceHealth.healthy:
            api_m = self.metrics[ServiceName.api]
            self.metrics[ServiceName.api] = api_m.model_copy(
                update={
                    "memory_pct": min(100.0, api_m.memory_pct + 1.5),
                    "latency_ms": min(1200.0, api_m.latency_ms + 35),
                    "error_rate_pct": min(100.0, api_m.error_rate_pct + 1.0),
                }
            )

        if self.task_id == "hard_cascading_failure":
            if self.health[ServiceName.api] != ServiceHealth.healthy:
                db_m = self.metrics[ServiceName.db]
                self.metrics[ServiceName.db] = db_m.model_copy(
                    update={"cpu_pct": min(100.0, db_m.cpu_pct + 0.8), "latency_ms": min(1500.0, db_m.latency_ms + 40)}
                )
            if self.health[ServiceName.db] == ServiceHealth.healthy and self.health[ServiceName.api] == ServiceHealth.healthy:
                self.metrics[ServiceName.cache] = self.metrics[ServiceName.cache].model_copy(
                    update={"cpu_pct": 52, "memory_pct": 58, "latency_ms": 35, "error_rate_pct": 2}
                )
                self.metrics[ServiceName.auth] = self.metrics[ServiceName.auth].model_copy(
                    update={"cpu_pct": 49, "memory_pct": 54, "latency_ms": 48, "error_rate_pct": 1}
                )
                self.health[ServiceName.cache] = ServiceHealth.healthy

    def _severity_score(self) -> float:
        severity = 0.0
        for svc in ServiceName:
            m = self.metrics[svc]
            severity += (m.cpu_pct + m.memory_pct) / 200 + (m.latency_ms / 1000) + (m.error_rate_pct / 100)
            if self.health[svc] == ServiceHealth.down:
                severity += 2.5
            elif self.health[svc] == ServiceHealth.degraded:
                severity += 1.0
        severity += len(self.active_alerts) * 0.2
        return severity

    def _is_recovered(self) -> bool:
        for svc in ServiceName:
            m = self.metrics[svc]
            if self.health[svc] != ServiceHealth.healthy:
                return False
            if m.cpu_pct > 75 or m.memory_pct > 80 or m.latency_ms > 250 or m.error_rate_pct > 5:
                return False
        return True
