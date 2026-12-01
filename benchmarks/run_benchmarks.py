"""Run SkyNet against a fixed goal set and record per-model results."""

import argparse
import json
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = Path(__file__).resolve().parent
GOALS_PATH = BENCHMARK_DIR / "goals.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import llm
from agent.llm import LLMUnavailableError
from agent.orchestrator import ProjectExistsError, run_puppetmaster


def load_goals(path: Path = GOALS_PATH) -> list[str]:
    try:
        goals = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read benchmark goals from {path}: {error}") from error

    if (
        not isinstance(goals, list)
        or len(goals) != 5
        or any(not isinstance(goal, str) or not goal.strip() for goal in goals)
        or len(set(goals)) != len(goals)
    ):
        raise ValueError("goals.json must contain exactly five distinct, non-empty strings.")

    return goals


def _safe_model_name(model_name: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._-")
    if not safe_name:
        raise ValueError("Model name does not contain any filename-safe characters.")
    return safe_name[:100]


def _project_slug(model_name: str, run_stamp: str, goal_number: int) -> str:
    model_slug = re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-") or "model"
    return (
        f"benchmark-{model_slug[:20]}-{run_stamp}-{goal_number}-"
        f"{uuid.uuid4().hex[:6]}"
    )


def _aggregate_results(results: list[dict]) -> dict:
    total = len(results)
    passed = sum(result["passed"] for result in results)
    return {
        "total_goals": total,
        "passed_goals": passed,
        "failed_goals": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "time_seconds": round(
            sum(result["time_seconds"] for result in results), 2
        ),
        "retries": sum(result["retries"] for result in results),
    }


def _write_results(path: Path, payload: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def run_benchmarks(model_name: str, goals: list[str] | None = None) -> Path:
    selected_goals = load_goals() if goals is None else goals
    if len(selected_goals) != 5 or len(set(selected_goals)) != 5:
        raise ValueError("A benchmark run requires exactly five distinct goals.")

    llm.MODEL = model_name
    result_path = BENCHMARK_DIR / f"results_{_safe_model_name(model_name)}.json"
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    started_at = datetime.now(timezone.utc).isoformat()
    goal_results: list[dict] = []
    payload = {
        "model": model_name,
        "started_at": started_at,
        "results": goal_results,
        "summary": _aggregate_results(goal_results),
    }
    _write_results(result_path, payload)

    print(f"\nBenchmarking model: {model_name}")
    print(f"{'#':>2}  {'PASS':<5} {'TIME (s)':>9} {'RETRIES':>8}  GOAL")
    print("-" * 100)

    for number, goal in enumerate(selected_goals, start=1):
        project_slug = _project_slug(model_name, run_stamp, number)
        started = time.perf_counter()
        error_text = None

        try:
            summary = run_puppetmaster(
                goal=goal,
                project_slug=project_slug,
                auto_mode=True,
                reuse_existing=False,
            )
            passed = summary.success
            task_results = [
                {
                    "task_id": result.task.id,
                    "title": result.task.title,
                    "status": result.status,
                    "attempts": result.attempts,
                    "retries": result.retries,
                }
                for result in summary.results
            ]
            retries = sum(result.retries for result in summary.results)
        except (
            LLMUnavailableError,
            ProjectExistsError,
            ValueError,
            OSError,
            subprocess.SubprocessError,
        ) as error:
            passed = False
            task_results = []
            retries = 0
            error_text = f"{type(error).__name__}: {error}"

        elapsed = round(time.perf_counter() - started, 2)
        record = {
            "goal_number": number,
            "goal": goal,
            "project_slug": project_slug,
            "passed": passed,
            "time_seconds": elapsed,
            "retries": retries,
            "tasks": task_results,
        }
        if error_text is not None:
            record["error"] = error_text

        goal_results.append(record)
        payload["summary"] = _aggregate_results(goal_results)
        _write_results(result_path, payload)
        status = "PASS" if passed else "FAIL"
        print(f"{number:>2}  {status:<5} {elapsed:>9.2f} {retries:>8}  {goal}")
        if error_text:
            print(f"    Error: {error_text}")

    payload["finished_at"] = datetime.now(timezone.utc).isoformat()
    payload["summary"] = _aggregate_results(goal_results)
    _write_results(result_path, payload)

    aggregate = payload["summary"]
    print("-" * 100)
    print(
        f"Pass rate: {aggregate['passed_goals']}/{aggregate['total_goals']} "
        f"({aggregate['pass_rate']:.0%}) | "
        f"Time: {aggregate['time_seconds']:.2f}s | "
        f"Retries: {aggregate['retries']}"
    )
    print(f"Results saved to {result_path}")
    return result_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark SkyNet across a fixed set of project goals."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Ollama model name, for example qwen2.5-coder:7b",
    )
    args = parser.parse_args()

    try:
        run_benchmarks(args.model)
    except ValueError as error:
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    sys.exit(main())
