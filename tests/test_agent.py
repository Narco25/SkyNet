"""Tests for SkyNet itself. No Ollama needed: the model is replaced by a fake."""

import json
import re
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent import llm, orchestrator, reviewer, tools
from agent.context import extract_signatures, import_name_for, project_overview
from agent.models import FileChangeProposal, Task, TaskPlan, validate_source_path
from agent.state import StateManager


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    projects = (tmp_path / "projects").resolve()
    projects.mkdir()
    monkeypatch.setattr(tools, "PROJECTS_ROOT", projects)
    monkeypatch.setattr(tools, "LOG_DIR", (tmp_path / "logs").resolve())
    return projects


def make_task(task_id=1, path="mathops.py", title="Math ops"):
    return {
        "id": task_id,
        "title": title,
        "description": "d",
        "file_path": path,
        "interface": "def add(a, b) -> int  # sum",
        "acceptance_criteria": "adds",
    }


# ---------------------------------------------------------------- models

@pytest.mark.parametrize(
    "bad",
    [
        "/etc/passwd", "../x.py", "a/../../x.py", "C:/x.py", "a\\b.py",
        "notes.txt", "tests/helper.py", "conftest.py", "test_thing.py",
        "thing_test.py", "my-module.py", "class.py", "",
    ],
)
def test_validate_source_path_rejects(bad):
    with pytest.raises(ValueError):
        validate_source_path(bad)


def test_validate_source_path_accepts_and_normalises():
    assert validate_source_path("./pkg/mod.py") == "pkg/mod.py"
    assert validate_source_path("src/features/auth/utils.py") == (
        "src/features/auth/utils.py"
    )


def test_plan_requires_between_two_and_five_unique_tasks():
    base = {"project_name": "p", "summary": "s"}

    with pytest.raises(ValidationError):
        TaskPlan.model_validate({**base, "tasks": [make_task()]})

    with pytest.raises(ValidationError):
        TaskPlan.model_validate(
            {**base, "tasks": [make_task(1, "a.py"), make_task(2, "a.py")]}
        )

    with pytest.raises(ValidationError):
        TaskPlan.model_validate(
            {**base, "tasks": [make_task(1, "a.py"), make_task(1, "b.py")]}
        )

    plan = TaskPlan.model_validate(
        {**base, "tasks": [make_task(1, "a.py"), make_task(2, "b.py")]}
    )
    assert len(plan.tasks) == 2


def test_proposal_strips_code_fences_and_adds_newline():
    proposal = FileChangeProposal(full_file_content="```python\nx = 1\n```")
    assert proposal.full_file_content == "x = 1\n"

    with pytest.raises(ValidationError):
        FileChangeProposal(full_file_content="   \n")


def test_state_manager_round_trips_plan_and_task_statuses(tmp_path):
    plan = TaskPlan.model_validate(
        {
            "project_name": "demo",
            "summary": "two tasks",
            "tasks": [make_task(1, "mathops.py"), make_task(2, "stats.py")],
        }
    )
    manager = StateManager(tmp_path)
    statuses = {1: "verified", 2: "in_progress"}

    manager.save("goal", plan, statuses)
    loaded = manager.load()

    assert loaded.goal == "goal"
    assert loaded.plan == plan
    assert loaded.task_statuses == statuses


# ----------------------------------------------------------------- tools

def test_path_guard(workspace):
    tools.create_project("demo")

    for bad in ["../other.py", "/etc/passwd", "a/../../x.py", "."]:
        with pytest.raises(ValueError):
            tools.resolve_project_file("demo", bad)

    with pytest.raises(ValueError):
        tools.validate_project_slug("Bad_Name")

    with pytest.raises(ValueError):
        tools.validate_project_slug("../escape")


def test_symlink_escape_blocked(workspace, tmp_path):
    project = tools.create_project("demo")
    outside = tmp_path / "outside"
    outside.mkdir()

    try:
        (project / "link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not available")

    with pytest.raises(ValueError):
        tools.resolve_project_file("demo", "link/secret.py")


def test_write_size_cap_and_listing_ignores_caches(workspace):
    tools.create_project("demo")

    with pytest.raises(ValueError):
        tools.write_project_file("demo", "big.py", "x" * (tools.MAX_FILE_BYTES + 1))

    tools.write_project_file("demo", "a.py", "x = 1\n")
    tools.write_project_file("demo", "__pycache__/a.pyc", "junk")
    assert tools.list_project_files("demo") == ["a.py"]


# --------------------------------------------------------------- context

def test_extract_signatures_and_overview(workspace):
    source = (
        "LIMIT = 3\n"
        "def add(a: int, b: int = 0) -> int:\n    '''Sum.'''\n    return a + b\n"
        "def _private(): pass\n"
        "class Box(Base):\n"
        "    def __init__(self, v): self.v = v\n"
        "    def get(self) -> int: return self.v\n"
        "    def _hidden(self): pass\n"
    )
    sigs = extract_signatures(source)
    assert "def add(a: int, b: int=0) -> int  # Sum." in sigs
    assert "_private" not in sigs and "_hidden" not in sigs
    assert "class Box(Base):" in sigs and "def __init__(self, v)" in sigs
    assert "LIMIT = ..." in sigs

    tools.create_project("demo")
    tools.write_project_file("demo", "pkg/mod.py", source)
    tools.write_project_file("demo", "tests/test_x.py", "def test_x(): pass\n")
    overview = project_overview("demo")
    assert "pkg.mod" in overview and "test_x" not in overview
    assert import_name_for("pkg/mod.py") == "pkg.mod"


# -------------------------------------------------------------- reviewer

def test_compile_review_reports_syntax_errors(workspace):
    tools.create_project("demo")
    tools.write_project_file("demo", "bad.py", "def f(:\n")
    result = reviewer.compile_review("demo", "bad.py")
    assert not result.passed and "SyntaxError" in result.stderr

    assert not reviewer.compile_review("demo", "missing.py").passed


def test_run_command_only_allows_current_interpreter(workspace):
    tools.create_project("demo")

    with pytest.raises(ValueError):
        reviewer.run_command("demo", ["rm", "-rf", "/"])


def test_format_code_tool_formats_project_file(workspace):
    tools.create_project("demo")
    tools.write_project_file("demo", "src/example.py", "def add(a,b):\n return a+b\n")

    result = tools.TOOL_REGISTRY.run("format_code", "demo", "src/example.py")

    assert result.passed
    assert tools.read_project_file("demo", "src/example.py") == (
        "def add(a, b):\n    return a + b\n"
    )


def test_tool_registry_rejects_unknown_tool():
    with pytest.raises(ValueError, match="Unknown tool"):
        tools.TOOL_REGISTRY.run("unknown", "demo", "example.py")


def test_build_task_runs_formatter_before_reviewer(workspace, monkeypatch):
    tools.create_project("demo")
    plan = TaskPlan.model_validate(
        {
            "project_name": "demo",
            "summary": "example",
            "tasks": [
                make_task(1, "example.py"),
                make_task(2, "other.py"),
            ],
        }
    )
    task = plan.tasks[0]
    sequence = []
    success = reviewer.ReviewResult(
        reviewer.CommandResult(["compile"], 0),
        reviewer.CommandResult(["pytest"], 0),
    )
    monkeypatch.setattr(
        orchestrator,
        "propose_file_change",
        lambda **kwargs: FileChangeProposal(full_file_content="def run(): pass"),
    )
    monkeypatch.setattr(orchestrator, "review_proposal", lambda *args: True)

    def format_code(name, project_slug, relative_path):
        sequence.append(name)
        return tools.ToolResult(name, True)

    def review(*args):
        sequence.append("review")
        return success

    monkeypatch.setattr(tools.TOOL_REGISTRY, "run", format_code)
    monkeypatch.setattr(orchestrator, "review_change", review)

    result = orchestrator.build_task(
        "goal", plan, task, "tests/test_example.py", "demo", auto_mode=True
    )

    assert result.status == orchestrator.VERIFIED
    assert sequence == ["format_code", "review"]


def test_build_task_escalates_after_three_reviewer_failures(workspace, monkeypatch):
    tools.create_project("demo")
    plan = TaskPlan.model_validate(
        {
            "project_name": "demo",
            "summary": "example",
            "tasks": [
                make_task(1, "example.py"),
                make_task(2, "other.py"),
            ],
        }
    )
    task = plan.tasks[0]
    monkeypatch.setattr(llm, "ESCALATION_MODEL", "local-repair-model")
    monkeypatch.setattr(
        orchestrator,
        "propose_file_change",
        lambda **kwargs: FileChangeProposal(full_file_content="def run(): return 0"),
    )
    monkeypatch.setattr(
        orchestrator,
        "repair_file_change",
        lambda **kwargs: FileChangeProposal(full_file_content="def run(): return 0"),
    )
    monkeypatch.setattr(orchestrator, "review_proposal", lambda *args: True)
    monkeypatch.setattr(
        tools.TOOL_REGISTRY,
        "run",
        lambda name, project_slug, relative_path: tools.ToolResult(name, True),
    )
    reviews = []

    def review(*args):
        reviews.append(args)
        if len(reviews) <= orchestrator.MAX_BUILD_ATTEMPTS:
            return reviewer.ReviewResult(
                reviewer.CommandResult(["compile"], 0),
                reviewer.CommandResult(["pytest"], 1, stderr=f"failure-{len(reviews)}"),
            )
        return reviewer.ReviewResult(
            reviewer.CommandResult(["compile"], 0),
            reviewer.CommandResult(["pytest"], 0),
        )

    captured = {}

    def escalate(**kwargs):
        captured.update(kwargs)
        return FileChangeProposal(full_file_content="def run(): return 1")

    monkeypatch.setattr(orchestrator, "review_change", review)
    monkeypatch.setattr(orchestrator, "escalate_file_change", escalate)

    result = orchestrator.build_task(
        "original goal",
        plan,
        task,
        "tests/test_example.py",
        "demo",
        auto_mode=True,
    )

    assert result.status == orchestrator.VERIFIED
    assert result.attempts == orchestrator.MAX_BUILD_ATTEMPTS + 1
    assert result.retries == orchestrator.MAX_BUILD_ATTEMPTS
    assert len(reviews) == orchestrator.MAX_BUILD_ATTEMPTS + 1
    assert captured["model"] == "local-repair-model"
    assert captured["goal"] == "original goal"
    assert captured["original_file_content"] == ""
    assert all(
        f"failure-{attempt}" in captured["reviewer_errors"]
        for attempt in range(1, orchestrator.MAX_BUILD_ATTEMPTS + 1)
    )


def test_docker_test_runner_captures_output_and_disables_network(workspace, monkeypatch):
    project = tools.create_project("demo")
    docker_calls = []
    responses = iter(
        [
            SimpleNamespace(returncode=0, stderr=""),
            SimpleNamespace(returncode=0),
        ]
    )

    def fake_run(command, **kwargs):
        docker_calls.append(command)
        return next(responses)

    class FakeProcess:
        returncode = 1

        def __init__(self, command, **kwargs):
            docker_calls.append(command)

        def communicate(self, timeout=None):
            return "test stdout", "test stderr"

    monkeypatch.setattr(reviewer.subprocess, "run", fake_run)
    monkeypatch.setattr(reviewer.subprocess, "Popen", FakeProcess)

    result = reviewer._run_tests_in_docker(
        project, [sys.executable, "-m", "pytest", "-q", "tests"]
    )

    assert result is not None
    assert result.return_code == 1
    assert result.stdout == "test stdout"
    assert result.stderr == "test stderr"
    assert "--network" in docker_calls[-1]
    assert docker_calls[-1][docker_calls[-1].index("--network") + 1] == "none"
    assert "python:3.11-slim" in reviewer.DOCKERFILE


def test_docker_unavailable_logs_warning_and_returns_none(
    workspace, monkeypatch, caplog
):
    project = tools.create_project("demo")
    monkeypatch.setattr(
        reviewer.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stderr="daemon is not running"
        ),
    )

    assert reviewer._run_tests_in_docker(project, ["python", "-m", "pytest"]) is None
    assert "running tests on the host" in caplog.text


def test_run_tests_falls_back_to_host_when_docker_unavailable(workspace, monkeypatch):
    tools.create_project("demo")
    tools.write_project_file("demo", "tests/test_example.py", "def test_ok(): pass\n")
    expected = reviewer.CommandResult([sys.executable], 0)
    calls = []

    monkeypatch.setattr(
        reviewer, "_run_tests_in_docker", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        reviewer,
        "run_command",
        lambda slug, command, timeout: calls.append((slug, command, timeout))
        or expected,
    )

    assert reviewer.run_tests("demo").passed
    assert calls and calls[0][0] == "demo"


def test_timeout_is_reported_not_raised(workspace):
    tools.create_project("demo")
    tools.write_project_file(
        "demo", "tests/test_loop.py", "def test_loop():\n    while True:\n        pass\n"
    )
    result = reviewer.run_tests("demo", "tests/test_loop.py", timeout=3)
    assert result.timed_out and not result.passed
    assert "Timed out" in result.stderr


def test_environment_is_minimal(workspace, monkeypatch):
    monkeypatch.setenv("SECRET_API_KEY", "hunter2")
    tools.create_project("demo")
    tools.write_project_file(
        "demo",
        "tests/test_env.py",
        "import os\n\ndef test_env():\n    assert 'SECRET_API_KEY' not in os.environ\n",
    )
    assert reviewer.run_tests("demo", "tests/test_env.py").passed


@pytest.mark.parametrize(
    "test_source, source_existed, expected_ok",
    [
        ("from mathops import add\ndef test_a():\n    assert add(1, 2) == 3\n", False, True),
        ("def test_a():\n    assert True\n", False, False),          # vacuous
        ("def test_a(:\n", False, False),                            # syntax error
        ("import numpy\ndef test_a(): pass\n", False, False),        # missing 3rd-party
        ("x = 1\n", False, False),                                   # nothing collected
        ("def test_a():\n    assert True\n", True, True),            # existing code
    ],
)
def test_assess_red_state(workspace, test_source, source_existed, expected_ok):
    tools.create_project("demo")
    tools.write_project_file("demo", "tests/test_t.py", test_source)
    result = reviewer.run_tests("demo", "tests/test_t.py")
    ok, message = reviewer.assess_red_state(result, "mathops", source_existed)
    assert ok is expected_ok, message


# ------------------------------------------------------------ llm layer

def test_structured_call_retries_with_feedback(monkeypatch):
    replies = iter(
        [
            "not json at all",
            '```json\n{"explanation": "x", "full_file_content": ""}\n```',
            '{"explanation": "x", "full_file_content": "y = 1"}',
        ]
    )
    seen = []

    def fake_chat(messages, response_format=None):
        seen.append(len(messages))
        return next(replies)

    monkeypatch.setattr(llm, "chat_messages", fake_chat)

    proposal = llm.structured_call("sys", "usr", FileChangeProposal, "builder")
    assert proposal.full_file_content == "y = 1\n"
    assert seen == [2, 4, 6]  # the conversation grows with corrections


def test_structured_call_gives_up(monkeypatch):
    monkeypatch.setattr(llm, "chat_messages", lambda m, response_format=None: "nope")

    with pytest.raises(llm.LLMOutputError):
        llm.structured_call("s", "u", FileChangeProposal, "builder", max_retries=1)


def test_structured_call_can_select_a_local_model(monkeypatch):
    seen = []

    def fake_chat(messages, response_format=None, model=None):
        seen.append(model)
        return '{"explanation": "x", "full_file_content": "y = 1"}'

    monkeypatch.setattr(llm, "chat_messages", fake_chat)
    llm.structured_call(
        "system",
        "user",
        FileChangeProposal,
        "escalation",
        model="local-repair-model",
    )

    assert seen == ["local-repair-model"]


def test_escalation_prompt_contains_original_context_and_review_errors(monkeypatch):
    captured = {}

    def fake_structured(system, user, model_class, what, model=None):
        captured.update(system=system, user=user, model=model)
        return FileChangeProposal(full_file_content="def run(): return 1")

    monkeypatch.setattr(llm, "structured_call", fake_structured)
    task = Task.model_validate(make_task(2, "src/main.py", "Main"))

    llm.escalate_file_change(
        goal="original goal",
        plan_summary="original plan",
        task=task,
        test_content="assert run() == 1",
        overview="# src/utils.py\ndef helper():",
        original_file_content="",
        failed_file_content="def run(): return 0",
        reviewer_errors="assertion failed",
        model="local-repair-model",
    )

    assert "Original Builder user prompt" in captured["user"]
    assert "original goal" in captured["user"]
    assert "def run(): return 0" in captured["user"]
    assert "assertion failed" in captured["user"]
    assert captured["model"] == "local-repair-model"


def test_builder_prompt_includes_existing_ast_signatures(monkeypatch):
    seen = {}

    def fake_structured(system, user, model_class, what):
        seen["system"] = system
        seen["user"] = user
        return FileChangeProposal(full_file_content="def main(): pass")

    monkeypatch.setattr(llm, "structured_call", fake_structured)
    task = Task.model_validate(make_task(2, "src/main.py", "Main"))

    llm.propose_file_change(
        goal="goal",
        plan_summary="summary",
        task=task,
        test_content="",
        overview="# src/utils.py (import as `src.utils`)\ndef helper(value):",
        existing_file_content="",
    )

    assert "AST signatures" in seen["user"]
    assert "src.utils" in seen["user"]
    assert "def helper(value)" in seen["user"]


# ------------------------------------------------------- end to end run

class FakeModel:
    """Plays every agent. The first mathops implementation is deliberately wrong."""

    PLAN = {
        "project_name": "demo",
        "summary": "two small modules",
        "tasks": [
            make_task(1, "mathops.py", "Math ops"),
            {**make_task(2, "stats.py", "Stats"), "interface": "def mean(xs) -> float"},
        ],
    }

    TESTS = {
        "mathops.py": "from mathops import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        "stats.py": "from stats import mean\n\ndef test_mean():\n    assert mean([1, 2, 3]) == 2\n",
    }

    CODE = {
        "mathops.py": "def add(a, b):\n    return a + b\n",
        "stats.py": (
            "from mathops import add\n\n"
            "def mean(xs):\n    total = 0\n    for x in xs:\n        total = add(total, x)\n"
            "    return total / len(xs)\n"
        ),
    }

    def __init__(self):
        self.calls = []

    def __call__(self, messages, response_format=None):
        system, user = messages[0]["content"], messages[-1]["content"]
        target = re.search(r"Target file: (\S+)", messages[1]["content"])
        target = target.group(1) if target else None

        if "Puppetmaster" in system:
            self.calls.append("plan")
            return json.dumps(self.PLAN)

        if "test-writing" in system:
            self.calls.append(f"tests:{target}")
            return json.dumps({"explanation": "t", "full_file_content": self.TESTS[target]})

        if "software builder" in system:
            self.calls.append(f"build:{target}")
            code = "def add(a, b):\n    return a - b\n" if target == "mathops.py" else self.CODE[target]
            return json.dumps({"explanation": "b", "full_file_content": code})

        if "repair agent" in system:
            self.calls.append(f"repair:{target}")
            assert "assert" in user  # the pytest failure was passed along
            return json.dumps({"explanation": "r", "full_file_content": self.CODE[target]})

        raise AssertionError("unexpected prompt")


def test_full_run_repairs_and_verifies(workspace, monkeypatch, capsys):
    fake = FakeModel()
    monkeypatch.setattr(llm, "chat_messages", fake)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")

    summary = orchestrator.run_puppetmaster("goal", "demo", auto_mode=True)

    assert summary.success
    assert [r.status for r in summary.results] == ["verified", "verified"]
    assert [r.retries for r in summary.results] == [1, 0]
    assert fake.calls == [
        "plan",
        "tests:mathops.py", "build:mathops.py", "repair:mathops.py",
        "tests:stats.py", "build:stats.py",
    ]
    assert summary.full_suite.passed

    events = [
        json.loads(line)["event_type"]
        for line in (tools.LOG_DIR / "agent_events.jsonl").read_text().splitlines()
    ]
    assert "plan_created" in events and "proposal_reviewed" in events
    assert events[-1] == "run_finished"


def test_rejection_stops_the_task(workspace, monkeypatch):
    monkeypatch.setattr(llm, "chat_messages", FakeModel())
    answers = iter(["y", "n", "y", "n"])  # accept tests, reject code, x2 tasks
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    summary = orchestrator.run_puppetmaster("goal", "demo", auto_mode=False)

    assert [r.status for r in summary.results] == ["rejected", "rejected"]
    assert not summary.success


def test_existing_project_requires_reuse(workspace, monkeypatch):
    tools.create_project("demo")
    tools.write_project_file("demo", "old.py", "x = 1\n")

    with pytest.raises(orchestrator.ProjectExistsError):
        orchestrator.run_puppetmaster("goal", "demo", auto_mode=True)


def test_resume_skips_verified_tasks_and_uses_saved_plan(workspace, monkeypatch):
    project = tools.create_project("demo")
    plan = TaskPlan.model_validate(FakeModel.PLAN)
    StateManager(project).save(
        "saved goal", plan, {1: "verified", 2: "pending"}
    )
    calls = []

    def prepare(*args, **kwargs):
        calls.append("prepare")
        return "tests/test_stats.py"

    def build(goal, plan, task, *args, **kwargs):
        calls.append(f"build:{task.id}:{goal}")
        return orchestrator.TaskResult(task, orchestrator.VERIFIED)

    monkeypatch.setattr(
        orchestrator, "plan_tasks", lambda goal: pytest.fail("replanned")
    )
    monkeypatch.setattr(orchestrator, "prepare_tests", prepare)
    monkeypatch.setattr(orchestrator, "build_task", build)
    monkeypatch.setattr(
        orchestrator,
        "run_full_suite",
        lambda slug: reviewer.CommandResult([], 0),
    )

    summary = orchestrator.run_puppetmaster(None, "demo", resume=True)

    assert [result.status for result in summary.results] == ["verified", "verified"]
    assert calls == ["prepare", "build:2:saved goal"]
    assert StateManager(project).load().task_statuses == {1: "verified", 2: "verified"}


def test_build_task_passes_prior_signatures_and_creates_nested_packages(
    workspace, monkeypatch
):
    tools.create_project("demo")
    tools.write_project_file("demo", "src/utils.py", "def helper(value):\n    return value\n")
    plan = TaskPlan.model_validate(
        {
            "project_name": "demo",
            "summary": "shared utility and entry point",
            "tasks": [
                make_task(1, "src/utils.py", "Utilities"),
                make_task(2, "src/features/app/main.py", "Main"),
            ],
        }
    )
    task = plan.tasks[1]
    tools.write_project_file(
        "demo",
        "tests/test_main.py",
        "from src.features.app.main import main\n\n"
        "def test_main():\n"
        "    assert main() == 1\n",
    )
    captured = {}

    def propose(**kwargs):
        captured["overview"] = kwargs["overview"]
        return FileChangeProposal(
            full_file_content="from src.utils import helper\n\ndef main():\n    return helper(1)\n"
        )

    monkeypatch.setattr(orchestrator, "propose_file_change", propose)
    monkeypatch.setattr(orchestrator, "review_proposal", lambda *args: True)

    result = orchestrator.build_task(
        "goal", plan, task, "tests/test_main.py", "demo", auto_mode=True
    )

    assert result.status == orchestrator.VERIFIED
    assert "# src/utils.py" in captured["overview"]
    assert "import as `src.utils`" in captured["overview"]
    assert "def helper(value)" in captured["overview"]
    assert (tools.resolve_project("demo") / "src" / "__init__.py").is_file()
    assert (
        tools.resolve_project("demo")
        / "src"
        / "features"
        / "__init__.py"
    ).is_file()
    assert (
        tools.resolve_project("demo")
        / "src"
        / "features"
        / "app"
        / "__init__.py"
    ).is_file()


def test_eof_on_input_rejects(monkeypatch):
    def raise_eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    proposal = FileChangeProposal(full_file_content="x = 1")
    assert orchestrator.ask_to_apply("a.py", proposal, auto_mode=True) is False
