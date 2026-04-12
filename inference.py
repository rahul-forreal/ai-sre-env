from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List

from openai import OpenAI
from pydantic import ValidationError

from models import Action
from server.environment import SREEnvironment, TASKS

SYSTEM_PROMPT = (
    "You are an SRE incident responder. "
    "Return only JSON with keys: action_type, service_name, replicas, log_filter, version. "
    "Choose exactly one valid action each turn to recover the system quickly."
)


@dataclass
class EpisodeResult:
    task_id: str
    total_reward: float
    steps: int
    success: bool
    grader_score: float


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def build_client() -> tuple[OpenAI, str]:
    model_name = _require_env("MODEL_NAME")
    base_url = _require_env("API_BASE_URL")
    api_key = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("HF_TOKEN (or OPENAI_API_KEY fallback) is required for inference")
    return OpenAI(base_url=base_url, api_key=api_key), model_name


def choose_action(client: OpenAI, model_name: str, observation: dict) -> Action:
    response = client.responses.create(
        model=model_name,
        temperature=0,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(observation, sort_keys=True)},
        ],
    )
    text = response.output_text.strip()
    try:
        return Action.model_validate_json(text)
    except ValidationError:
        return Action(action_type="no_op")


def run_episode(client: OpenAI, model_name: str, task_id: str, max_steps: int = 12) -> EpisodeResult:
    env = SREEnvironment(task_id=task_id, max_steps=max_steps)
    obs = env.reset(task_id=task_id, max_steps=max_steps)

    total_reward = 0.0
    done = False

    while not done:
        action = choose_action(client, model_name, obs.model_dump())
        obs, reward, done, info = env.step(action)
        total_reward += reward
        print(
            "[STEP] "
            f"task={task_id} step={env.step_count} action={action.action_type} reward={reward:.4f} "
            f"done={done} grader={info.grader_score:.4f}"
        )

    return EpisodeResult(
        task_id=task_id,
        total_reward=round(total_reward, 4),
        steps=env.step_count,
        success=env.state().done and env._is_recovered(),
        grader_score=env.grade(),
    )


def main() -> None:
    client, model_name = build_client()
    task_ids: List[str] = list(TASKS.keys())

    print(f"[START] tasks={task_ids} model={model_name}")
    results: List[EpisodeResult] = []

    for task_id in task_ids:
        result = run_episode(client, model_name=model_name, task_id=task_id, max_steps=12)
        results.append(result)
        print(
            "[RESULT] "
            f"task={result.task_id} reward={result.total_reward:.4f} steps={result.steps} "
            f"success={result.success} grader={result.grader_score:.4f}"
        )

    success_rate = sum(1 for r in results if r.success) / len(results)
    avg_reward = sum(r.total_reward for r in results) / len(results)
    avg_steps = sum(r.steps for r in results) / len(results)

    print(
        "[END] "
        f"success_rate={success_rate:.4f} avg_reward={avg_reward:.4f} avg_steps={avg_steps:.4f} "
        f"episodes={len(results)}"
    )


if __name__ == "__main__":
    main()
