# AI SRE ENVIRONMENT — Autonomous Incident Response System

Production-grade, deterministic OpenEnv environment for training and evaluating AI SRE agents on realistic incident response.

## 🎯 Main Objective (Hackathon-Focused)

Train/evaluate agents that can **diagnose and recover real-style microservice incidents** under pressure using structured actions and observability data.

The environment is intentionally designed for scoring on:
- Real-world utility
- OpenEnv spec compliance
- Deterministic grading + dense RL rewards
- Reproducible inference

---

## ✅ Pre-Submission Checklist (All must pass)

- [x] HF Space compatible Docker app (`Dockerfile`, FastAPI app on port 8000)
- [x] OpenEnv APIs: `reset()`, `step()`, `state()` with typed Pydantic models
- [x] Deterministic tasks (easy/medium/hard) with meaningful difficulty progression
- [x] Deterministic grader in `0.0..1.0`
- [x] Inference entrypoint at repo root: `inference.py`
- [x] OpenAI client usage in inference script with env-based API config
- [x] Structured stdout logs with `[START]`, `[STEP]`, `[END]`

---

## OpenEnv Compliance

Implemented interfaces:
- `reset(task_id, max_steps) -> Observation`
- `step(action) -> (Observation, reward, done, info)`
- `state() -> State`

Typed models:
- `Action`
- `Observation`
- `State`

Metadata file:
- `openenv.yaml`

---

## Simulated Production System

Services:
- `auth`, `db`, `api`, `cache`

Observability:
- per-service metrics: CPU, memory, latency, error rate, replicas
- structured logs + noisy logs
- active alerts
- service health (`healthy`, `degraded`, `down`)

Failure modes:
- service crash
- memory/resource saturation
- DB overload and cascading multi-service failure

---

## Action Space

Validated, safe action schema:
- `restart_service(service_name)`
- `scale_service(service_name, replicas)`
- `query_logs(service_name, filter)`
- `query_metrics(service_name)`
- `rollback_service(service_name, version)`
- `no_op()`

---

## Tasks

1. **Easy — `easy_service_crash`**
   - Fault: auth crash
   - Goal: diagnose + restart auth

2. **Medium — `medium_memory_leak`**
   - Fault: API memory leak causing saturation
   - Goal: diagnose resource issue + scale correctly

3. **Hard — `hard_cascading_failure`**
   - Fault: bad API release causing DB overload and cascade
   - Goal: correct multi-step remediation sequence

All tasks are deterministic.

---

## Reward + Grader

Dense reward includes:
- `+0.2` root-cause identification
- `+0.3` metric/severity improvement
- `+1.0` full recovery
- `-0.2` wrong/no-op action
- `-0.3` harmful action
- `-0.1` per step
- loop penalty for repeated identical actions

Deterministic grader (`0.0` to `1.0`) scores:
- root-cause identification
- expected action-sequence correctness
- full recovery
- efficiency (steps)

---

## Local Run Instructions (Errorless Setup Path)

### 1) Create environment and install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Run API server

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### 3) Quick checks

```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/reset \
  -H 'content-type: application/json' \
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

### 4) Static sanity check

```bash
python -m compileall -q models.py client.py server inference.py baseline_inference.py
```

---

## API/LLM Integration Setup (Mandatory for inference)

Before running `inference.py`, set:

```bash
export API_BASE_URL="https://<your-llm-endpoint>/v1"
export MODEL_NAME="<model-id>"
export HF_TOKEN="<token>"
```

Notes:
- `inference.py` uses `OpenAI(...)` client and reads `API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN`.
- `OPENAI_API_KEY` is accepted as a fallback token if `HF_TOKEN` is not set.

Run:

```bash
python inference.py
```

Expected logs format:
- `[START] ...`
- `[STEP] ...` (multiple lines)
- `[END] ...`

---

## Docker

Build and run:

```bash
docker build -t ai-sre-env .
docker run --rm -p 8000:8000 -e WORKERS=2 -e MAX_CONCURRENT_ENVS=256 ai-sre-env
```

---

## Files

- `models.py` — typed OpenEnv models
- `server/environment.py` — deterministic simulator + rewards + grader
- `server/app.py` — FastAPI `/health /reset /step /state /ws`
- `client.py` — HTTP/WS client helpers
- `openenv.yaml` — environment metadata
- `inference.py` — required hackathon inference entrypoint
- `baseline_inference.py` — compatibility wrapper to `inference.py`
