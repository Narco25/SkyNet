import json
import importlib
from types import SimpleNamespace

import pytest

benchmark_runner = importlib.import_module("benchmarks.run_benchmarks")
_aggregate_results = benchmark_runner._aggregate_results
load_goals = benchmark_runner.load_goals


def test_benchmark_goals_contains_five_distinct_entries():
    goals = load_goals()

    assert len(goals) == 5
    assert len(set(goals)) == 5


def test_load_goals_rejects_duplicate_entries(tmp_path):
    goals_file = tmp_path / "goals.json"
    goals_file.write_text(json.dumps(["same"] * 5), encoding="utf-8")

    with pytest.raises(ValueError, match="five distinct"):
        load_goals(goals_file)


def test_aggregate_results_reports_rate_time_and_retries():
    summary = _aggregate_results(
        [
            {"passed": True, "time_seconds": 12.5, "retries": 1},
            {"passed": False, "time_seconds": 8.25, "retries": 2},
        ]
    )

    assert summary == {
        "total_goals": 2,
        "passed_goals": 1,
        "failed_goals": 1,
        "pass_rate": 0.5,
        "time_seconds": 20.75,
        "retries": 3,
    }


def test_run_benchmarks_saves_per_goal_and_model_summary(tmp_path, monkeypatch):
    goals = [f"goal {index}" for index in range(5)]
    calls = []

    def fake_run(goal, project_slug, auto_mode, reuse_existing):
        calls.append((goal, project_slug, auto_mode, reuse_existing))
        task = SimpleNamespace(id=1, title="Example task")
        task_result = SimpleNamespace(
            task=task,
            status="verified",
            attempts=2,
            retries=1,
        )
        return SimpleNamespace(success=True, results=[task_result])

    monkeypatch.setattr(benchmark_runner, "BENCHMARK_DIR", tmp_path)
    monkeypatch.setattr(benchmark_runner, "run_puppetmaster", fake_run)

    result_path = benchmark_runner.run_benchmarks("qwen2.5-coder:7b", goals)
    payload = json.loads(result_path.read_text(encoding="utf-8"))

    assert result_path.name == "results_qwen2.5-coder_7b.json"
    assert len(calls) == 5
    assert all(call[2:] == (True, False) for call in calls)
    assert len({call[1] for call in calls}) == 5
    assert len(payload["results"]) == 5
    assert payload["summary"]["pass_rate"] == 1.0
    assert payload["summary"]["retries"] == 5
