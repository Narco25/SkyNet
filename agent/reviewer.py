"""Verification of generated code.

Tests use a network-disabled Docker container when available. If Docker is
unavailable, host execution remains a compatibility fallback, not a sandbox.
The project directory is mounted into the container, so Docker is defense in
depth rather than a boundary against a Docker/kernel escape.
"""

import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from agent.context import clip
from agent.tools import resolve_project, resolve_project_file

DEFAULT_TIMEOUT = 60
MAX_OUTPUT_CHARS = 6000
MAX_ERROR_CHARS = 4000
DOCKER_IMAGE = "skynet-pytest-runner:py311"
DOCKERFILE = "FROM python:3.11-slim\nRUN python -m pip install --no-cache-dir 'pytest>=7.0'\n"

MAX_MEMORY_BYTES = 2 * 1024**3
MAX_FILE_WRITE_BYTES = 50 * 1024**2

# Environment variables that are safe and sometimes necessary to pass through.
_PASSTHROUGH_ENV = (
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "LANG",
    "LC_ALL",
)

_LOGGER = logging.getLogger(__name__)


@dataclass
class CommandResult:
    command: list[str]
    return_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False

    @property
    def passed(self) -> bool:
        return self.return_code == 0 and not self.timed_out

    def combined_output(self) -> str:
        parts = [self.stdout.strip(), self.stderr.strip()]
        return "\n".join(part for part in parts if part)


@dataclass
class ReviewResult:
    compile: CommandResult
    tests: CommandResult | None

    @property
    def passed(self) -> bool:
        if not self.compile.passed:
            return False

        return self.tests is not None and self.tests.passed

    def error_text(self) -> str:
        """The failure details to hand to the repair agent."""
        if not self.compile.passed:
            return clip(self.compile.combined_output(), MAX_ERROR_CHARS)

        if self.tests is not None and not self.tests.passed:
            return clip(self.tests.combined_output(), MAX_ERROR_CHARS)

        return ""


def _minimal_env(home: str) -> dict[str, str]:
    env = {
        key: os.environ[key] for key in _PASSTHROUGH_ENV if key in os.environ
    }

    env.update(
        {
            "HOME": home,
            "USERPROFILE": home,
            "TMPDIR": home,
            "TEMP": home,
            "TMP": home,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
        }
    )

    return env


def _limit_resources(cpu_seconds: int):
    """Return a preexec_fn applying resource limits (POSIX only)."""

    def apply() -> None:
        import resource

        limits = (
            ("RLIMIT_CPU", cpu_seconds),
            ("RLIMIT_FSIZE", MAX_FILE_WRITE_BYTES),
            ("RLIMIT_AS", MAX_MEMORY_BYTES),
        )

        for name, value in limits:
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError, AttributeError):
                # Not every platform supports every limit (e.g. macOS RLIMIT_AS).
                pass

    return apply


def _kill(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run_command(
    project_slug: str,
    command: list[str],
    timeout: int = DEFAULT_TIMEOUT,
) -> CommandResult:
    """Run a Python command inside the project directory.

    Only commands that start with the current interpreter are allowed.
    """
    if not command or command[0] != sys.executable:
        raise ValueError("Only commands run with the current Python interpreter are allowed.")

    project_path = resolve_project(project_slug)

    with tempfile.TemporaryDirectory(prefix="skynet-home-") as home:
        extra = {}

        if os.name == "posix":
            extra["start_new_session"] = True
            extra["preexec_fn"] = _limit_resources(timeout + 5)

        process = subprocess.Popen(
            command,
            cwd=project_path,
            env=_minimal_env(home),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            **extra,
        )

        timed_out = False

        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill(process)

            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""

        if timed_out:
            stderr = f"{stderr}\nTimed out after {timeout}s and was killed. " \
                     "The code may contain an infinite loop or be waiting for input."

        return CommandResult(
            command=command,
            return_code=-1 if timed_out else process.returncode,
            stdout=clip(stdout or "", MAX_OUTPUT_CHARS),
            stderr=clip(stderr or "", MAX_OUTPUT_CHARS),
            timed_out=timed_out,
        )


def _run_tests_in_docker(
    project_dir: Path,
    command: list[str] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> CommandResult | None:
    """Run pytest in a network-isolated container.

    Return None when Docker is unavailable so the caller can use the host fallback.
    """
    if command is None:
        command = [
            "python",
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
        ]

    try:
        availability = subprocess.run(
            ["docker", "info"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            shell=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        _LOGGER.warning("Docker is unavailable (%s); running tests on the host.", error)
        return None

    if availability.returncode != 0:
        detail = clip(availability.stderr.strip(), 500)
        _LOGGER.warning(
            "Docker daemon is unavailable%s; running tests on the host.",
            f": {detail}" if detail else "",
        )
        return None

    image_check = subprocess.run(
        ["docker", "image", "inspect", DOCKER_IMAGE],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
        shell=False,
    )
    if image_check.returncode != 0:
        build = subprocess.run(
            ["docker", "build", "--tag", DOCKER_IMAGE, "-"],
            input=DOCKERFILE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            shell=False,
        )
        if build.returncode != 0:
            return CommandResult(
                ["docker", "build", "--tag", DOCKER_IMAGE, "-"],
                build.returncode,
                clip(build.stdout or "", MAX_OUTPUT_CHARS),
                clip(build.stderr or "", MAX_OUTPUT_CHARS),
            )

    container_name = f"skynet-tests-{uuid.uuid4().hex}"
    docker_command = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--memory",
        "2g",
        "--cpus",
        "2",
        "--pids-limit",
        "128",
        "--mount",
        f"type=bind,source={project_dir.resolve()},target=/workspace",
        "--workdir",
        "/workspace",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONUNBUFFERED=1",
        DOCKER_IMAGE,
        "python",
        *command[1:],
    ]

    process = subprocess.Popen(
        docker_command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )

    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        try:
            subprocess.run(
                ["docker", "stop", "--time", "1", container_name],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=5,
                shell=False,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired) as error:
            _LOGGER.warning("Could not stop timed-out test container: %s", error)
        stderr = (
            f"{stderr}\nTimed out after {timeout}s and the container was stopped. "
            "The tests may contain an infinite loop or be waiting for input."
        )
        return CommandResult(
            docker_command,
            -1,
            clip(stdout or "", MAX_OUTPUT_CHARS),
            clip(stderr, MAX_OUTPUT_CHARS),
            timed_out=True,
        )

    return CommandResult(
        docker_command,
        process.returncode,
        clip(stdout or "", MAX_OUTPUT_CHARS),
        clip(stderr or "", MAX_OUTPUT_CHARS),
    )


def compile_review(project_slug: str, relative_path: str) -> CommandResult:
    """Syntax-check a file in-process. Compiling never executes the code."""
    command = ["compile", relative_path]
    file_path = resolve_project_file(project_slug, relative_path)

    if not file_path.is_file():
        return CommandResult(command, 1, "", f"File does not exist: {relative_path}")

    try:
        compile(file_path.read_text(encoding="utf-8"), relative_path, "exec")
    except SyntaxError as error:
        detail = (error.text or "").rstrip()
        message = f"SyntaxError in {relative_path}, line {error.lineno}: {error.msg}"
        return CommandResult(command, 1, "", f"{message}\n{detail}".rstrip())
    except (ValueError, RecursionError) as error:
        return CommandResult(command, 1, "", f"Could not compile {relative_path}: {error}")

    return CommandResult(command, 0)


def run_tests(
    project_slug: str,
    target: str = "tests",
    stop_on_first_failure: bool = True,
    timeout: int = DEFAULT_TIMEOUT,
) -> CommandResult:
    """Run pytest on one test file, or on the whole tests/ directory."""
    project_path = resolve_project(project_slug)
    target_path = resolve_project_file(project_slug, target)

    if not target_path.exists():
        return CommandResult(
            ["pytest", target],
            1,
            "",
            f"Verification failed: {target} not found.",
        )

    relative = target_path.relative_to(project_path).as_posix()

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
    ]

    if stop_on_first_failure:
        command.append("-x")

    command.append(relative)

    docker_result = _run_tests_in_docker(project_path, command, timeout=timeout)
    if docker_result is not None:
        return docker_result

    return run_command(project_slug, command, timeout=timeout)


def run_full_suite(project_slug: str) -> CommandResult:
    """Run every test, without stopping at the first failure."""
    return run_tests(project_slug, "tests", stop_on_first_failure=False, timeout=120)


def review_change(
    project_slug: str,
    relative_path: str,
    test_path: str,
) -> ReviewResult:
    """Compile the changed file, then run only the tests for this task."""
    compile_result = compile_review(project_slug, relative_path)

    if not compile_result.passed:
        return ReviewResult(compile=compile_result, tests=None)

    return ReviewResult(
        compile=compile_result,
        tests=run_tests(project_slug, test_path),
    )


def assess_red_state(
    result: CommandResult,
    import_name: str,
    source_existed: bool,
) -> tuple[bool, str]:
    """Decide whether freshly written tests are in a healthy 'red' state.

    Before implementation, good tests should fail by assertion or by being
    unable to import the module under test. Tests that pass without an
    implementation, fail to compile, collect nothing, or need unavailable
    third-party modules are broken and should be rewritten.

    Returns (ok, message). The message is addressed to the test writer.
    """
    output = result.combined_output()

    if result.timed_out:
        return False, "The tests timed out. Remove any infinite loops or blocking calls."

    code = result.return_code

    if code == 0:
        if source_existed:
            return True, "Tests already pass against the existing file."

        return False, (
            f"The tests passed even though `{import_name}` does not exist yet, "
            "so they do not exercise the module. Import the module under test "
            "and assert on its behavior."
        )

    if code == 5:
        return False, (
            "pytest collected no tests. Write functions named test_* "
            "at module level."
        )

    if code == 1:
        return True, "Tests fail as expected before implementation."

    if code == 2:
        if "SyntaxError" in output:
            return False, f"The test file has a syntax error:\n{clip(output, 1500)}"

        missing = re.search(r"No module named '([^']+)'", output)

        if missing:
            name = missing.group(1)

            if name == import_name or import_name.startswith(name + "."):
                return True, "Tests fail as expected: the module does not exist yet."

            return False, (
                f"The tests import `{name}`, which is not available. Use only "
                f"pytest, the standard library, and the module under test "
                f"`{import_name}`."
            )

        if "ImportError" in output:
            return True, "Tests fail as expected: imported names do not exist yet."

        return False, f"pytest could not collect the tests:\n{clip(output, 1500)}"

    return False, f"pytest exited with unexpected code {code}:\n{clip(output, 1500)}"