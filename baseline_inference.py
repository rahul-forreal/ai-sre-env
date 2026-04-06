from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List

from openai import OpenAI

from models import Action
from server.environment import SREEnvironment


SYSTEM_PROMPT = """You are an SRE incident responder. Return only JSON with keys: action_type, service_name, replicas, log_filter, version.\nChoose exactly one valid action each turn to recover the system quickly."""


@dataclass
class EpisodeResult:
    task_id: str
    total_reward: float
    steps: int
    success: bool
    grader_score: float


def choose_action(client: OpenAI, observation: dict) -> Action:
    response = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        temperature=0,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(observation)},
        ],
    )
    text = response.output_text.strip()
    return Action.model_validate_json(text)


def run_episode(client: OpenAI, task_id: str, max_steps: int = 12) -> EpisodeResult:
    env = SREEnvironment(task_id=task_id, max_steps=max_steps)
    obs = env.reset(task_id=task_id, max_steps=max_steps)

    total_reward = 0.0
    done = False
    while not done:
        action = choose_action(client, obs.model_dump())
        obs, reward, done, _info = env.step(action)
        total_reward += reward

    return EpisodeResult(
        task_id=task_id,
        total_reward=round(total_reward, 4),
        steps=env.step_count,
        success=env.state().done and env._is_recovered(),
        grader_score=env.grade(),
    )


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    task_ids = ["easy_service_crash", "medium_memory_leak", "hard_cascading_failure"]
    results: List[EpisodeResult] = []

    for task_id in task_ids:
        result = run_episode(client, task_id=task_id, max_steps=12)
        results.append(result)
        print(
            f"task={result.task_id} reward={result.total_reward} "
            f"steps={result.steps} success={result.success} grader={result.grader_score}"
        )

    success_rate = sum(1 for r in results if r.success) / len(results)
    avg_reward = sum(r.total_reward for r in results) / len(results)
    avg_steps = sum(r.steps for r in results) / len(results)
    print("---")
    print(f"success_rate={success_rate:.2f}")
    print(f"avg_reward={avg_reward:.3f}")
    print(f"avg_steps={avg_steps:.2f}")


if __name__ == "__main__":
    main()
