# AI SRE ENVIRONMENT — Autonomous Incident Response System

An OpenEnv-compatible reinforcement learning environment for training AI agents to operate as Site Reliability Engineers during production incidents.

## Why this environment matters

Real incidents are multi-signal and high-pressure: metrics, logs, alerts, and service dependencies must be combined into high-quality decisions quickly. This environment reproduces those conditions in a deterministic microservice simulation suitable for both policy training and benchmark-style evaluation.

## OpenEnv Compliance

Core environment APIs are implemented in `SREEnvironment`:

- `reset(task_id, max_steps) -> Observation`
- `step(action) -> (Observation, reward, done, info)`
- `state() -> State`

Typed Pydantic models are provided for:

- `Action`
- `Observation`
- `State`

The OpenEnv metadata file is `openenv.yaml`.

## Simulated System

Services:

- `auth`
- `db`
- `api`
- `cache`

Each service has metrics:

- CPU %
- Memory %
- Latency (ms)
- Error rate %
- Replicas

Observability signals:

- structured logs + noise
- active alerts
- service health state (`healthy`, `degraded`, `down`)

## Action Space

The agent selects one typed action each step:

- `restart_service(service_name)`
- `scale_service(service_name, replicas)`
- `query_logs(service_name, filter)`
- `query_metrics(service_name)`
- `rollback_service(service_name, version)`
- `no_op()`

Input validation is strict via Pydantic model-level validation.

## Observation Space

Each observation includes:

- `recent_logs: Dict[service, List[str]]`
- `metrics: Dict[service, ServiceMetrics]`
- `active_alerts: List[str]`
- `service_health: Dict[service, ServiceHealth]`
- `previous_actions: List[Action]`
- `episode_id`, `task_id`, `step_count`

## Hidden State

State tracks:

- `episode_id`
- `task_id`
- `step_count` and `max_steps`
- hidden truth (`root_cause`, expected action sequence)
- current service statuses
- metrics
- action history
- whether root-cause reward has already been granted

## Tasks (Deterministic)

### 1) Easy — `easy_service_crash`

- Fault: `auth` process crash after config reload.
- Signals: `AUTH_DOWN`, API latency/errors due to auth dependency.
- Expected remediation: query auth logs, restart auth.

### 2) Medium — `medium_memory_leak`

- Fault: API memory leak causing DB pressure.
- Signals: high API RSS growth, high latency, rising DB queue pressure.
- Expected remediation: query API metrics, scale API replicas.

### 3) Hard — `hard_cascading_failure`

- Fault: bad API release overloading DB and cascading to cache/auth.
- Signals: DB CPU/latency critical, retry storm, query fanout.
- Expected remediation sequence: diagnose DB/API, rollback API to `3.4.0`, scale DB, restart auth.

## Reward Shaping

Dense reward is provided per step:

- `+0.2` when correct root-cause evidence is identified
- `+0.3` when severity score improves (metrics/health/alerts)
- `+1.0` on full system recovery
- `-0.2` wrong/no-op actions
- `-0.3` harmful actions (disruptive restart, bad rollback, downscale during outage)
- `-0.1` step cost each action
- loop penalty for repeated identical actions

## Deterministic Grader (0.0 to 1.0)

`grade()` combines:

- root-cause identification credit
- action-sequence correctness
- full recovery outcome
- efficiency (lower step count is better)

All components are deterministic.

## Server + Endpoints

FastAPI app exposes:

- `GET /health`
- `POST /reset`
- `POST /step`
- `GET /state`
- `WS /ws`

### Session behavior

- HTTP: `/reset` creates a session ID mapped to an isolated environment.
- WebSocket: each WS connection gets an isolated environment instance.

Scaling controls (env vars):

- `WORKERS` (uvicorn worker count)
- `MAX_CONCURRENT_ENVS` (session manager capacity)

## Baseline Inference Script

`baseline_inference.py`:

- reads `OPENAI_API_KEY`
- uses OpenAI Responses API
- runs all tasks (`easy`, `medium`, `hard`)
- reports per-task reward, success, steps, grader score
- prints aggregate success rate and averages

## Local Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server.app:app --reload
```

## Quick API Usage

```bash
curl -X POST http://localhost:8000/reset -H 'content-type: application/json' \
  -d '{"task_id":"easy_service_crash","max_steps":12}'
```

```bash
curl -X POST 'http://localhost:8000/step?session_id=<SESSION_ID>' \
  -H 'content-type: application/json' \
  -d '{"action_type":"query_logs","service_name":"auth"}'
```

```bash
curl 'http://localhost:8000/state?session_id=<SESSION_ID>'
```

## Docker Deployment

```bash
docker build -t ai-sre-env .
docker run --rm -p 8000:8000 -e WORKERS=2 -e MAX_CONCURRENT_ENVS=256 ai-sre-env
```

## Hugging Face Spaces

This app is compatible with Docker Spaces:

- include repository files and Dockerfile
- set optional env vars (`WORKERS`, `MAX_CONCURRENT_ENVS`)
- expose port `8000`

## Baseline Result Template

When you run `python baseline_inference.py`, capture output like:

- `task=easy_service_crash reward=... steps=... success=... grader=...`
- `task=medium_memory_leak ...`
- `task=hard_cascading_failure ...`
- aggregate summary (`success_rate`, `avg_reward`, `avg_steps`)

These values are reproducible for deterministic environment dynamics, contingent on deterministic agent prompting and model behavior.
