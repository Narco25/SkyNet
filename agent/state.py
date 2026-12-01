import json
from dataclasses import dataclass
from pathlib import Path

from agent.models import TaskPlan

STATE_FILENAME = ".skynet_state.json"
TASK_STATUSES = {
    "pending",
    "in_progress",
    "verified",
    "failed",
    "rejected",
    "skipped",
}


@dataclass
class RunState:
    goal: str
    plan: TaskPlan
    task_statuses: dict[int, str]


class StateManager:
    def __init__(self, project_dir: Path):
        self.state_path = project_dir / STATE_FILENAME

    def save(
        self,
        goal: str,
        plan: TaskPlan,
        task_statuses: dict[int, str],
    ) -> None:
        state = {
            "goal": goal,
            "plan": plan.model_dump(),
            "task_statuses": {
                str(task_id): status for task_id, status in task_statuses.items()
            },
        }
        temporary_path = self.state_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.state_path)

    def load(self) -> RunState:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            goal = data["goal"]
            plan = TaskPlan.model_validate(data["plan"])
            raw_statuses = data["task_statuses"]
        except FileNotFoundError as error:
            raise ValueError(
                f"No saved run state found at {self.state_path}."
            ) from error
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid saved run state at {self.state_path}: {error}") from error

        if not isinstance(goal, str) or not isinstance(raw_statuses, dict):
            raise ValueError(f"Invalid saved run state at {self.state_path}.")

        try:
            task_statuses = {
                int(task_id): status for task_id, status in raw_statuses.items()
            }
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid task statuses in saved run state at {self.state_path}."
            ) from error

        task_ids = {task.id for task in plan.tasks}
        if set(task_statuses) != task_ids or any(
            not isinstance(status, str) or status not in TASK_STATUSES
            for status in task_statuses.values()
        ):
            raise ValueError(
                f"Invalid task statuses in saved run state at {self.state_path}."
            )

        return RunState(goal, plan, task_statuses)
