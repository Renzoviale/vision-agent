"""Workflow engine — state machine that tracks onboarding progress per software."""

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.pipeline.vision import ScreenAnalysis

logger = logging.getLogger(__name__)


@dataclass
class WorkflowStep:
    id: str
    instruction: str
    expected_software: str | None = None
    expected_page: str | None = None
    success_condition: str = ""
    error_guidance: str = ""
    next_step: str | None = None
    terminal: bool = False


@dataclass
class StepResult:
    current_step_id: str
    instruction: str
    matched: bool
    error_guidance: str | None = None
    is_complete: bool = False


class WorkflowEngine:
    """Loads a YAML workflow definition and tracks step-by-step progress.

    The engine exposes `advance(screen_analysis)` which checks if the current
    screen matches the expected state for the current step. If it does, the
    engine moves to the next step. If not, it returns guidance for the current step.
    """

    def __init__(self):
        self._steps: dict[str, WorkflowStep] = {}
        self._start_step_id: str | None = None
        self._current_step_id: str | None = None
        self._name: str = ""
        self._description: str = ""

    @property
    def name(self) -> str:
        return self._name

    @property
    def current_step(self) -> WorkflowStep | None:
        if self._current_step_id:
            return self._steps.get(self._current_step_id)
        return None

    @property
    def is_complete(self) -> bool:
        step = self.current_step
        return step is not None and step.terminal

    def load_yaml(self, path: str | Path) -> None:
        """Load a workflow definition from a YAML file."""
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        self._name = data.get("name", path.stem)
        self._description = data.get("description", "")
        self._steps = {}

        steps_data = data.get("steps", [])
        for i, step_data in enumerate(steps_data):
            expected = step_data.get("expected_screen", {})
            step = WorkflowStep(
                id=step_data["id"],
                instruction=step_data.get("instruction", ""),
                expected_software=expected.get("software"),
                expected_page=expected.get("page"),
                success_condition=step_data.get("success_condition", ""),
                error_guidance=step_data.get("error_guidance", ""),
                next_step=step_data.get("next", None),
                terminal=step_data.get("terminal", False),
            )
            self._steps[step.id] = step

            if i == 0:
                self._start_step_id = step.id

        self._current_step_id = self._start_step_id
        logger.info(
            f"Loaded workflow '{self._name}' with {len(self._steps)} steps. "
            f"Start: {self._start_step_id}"
        )

    def advance(self, screen: ScreenAnalysis) -> StepResult:
        """Check screen against current step and advance if matched.

        Returns a StepResult describing the current state and what to tell the user.
        """
        step = self.current_step
        if step is None:
            return StepResult(
                current_step_id="none",
                instruction="No workflow is active.",
                matched=False,
            )

        if step.terminal:
            return StepResult(
                current_step_id=step.id,
                instruction=step.instruction,
                matched=True,
                is_complete=True,
            )

        # Check if the screen matches what we expect for the current step's
        # *success condition* (meaning the user completed this step and we
        # should move to the next one).
        matched = self._screen_matches_success(screen, step)

        if matched and step.next_step:
            # Move to next step
            self._current_step_id = step.next_step
            next_step = self.current_step
            logger.info(f"Workflow advanced: {step.id} -> {step.next_step}")
            return StepResult(
                current_step_id=step.next_step,
                instruction=next_step.instruction if next_step else "",
                matched=True,
                is_complete=next_step.terminal if next_step else False,
            )

        # Not matched — return current step guidance
        return StepResult(
            current_step_id=step.id,
            instruction=step.instruction,
            matched=False,
            error_guidance=step.error_guidance if not matched else None,
        )

    def _screen_matches_success(self, screen: ScreenAnalysis, step: WorkflowStep) -> bool:
        """Heuristic check: does the screen state satisfy the step's success condition?

        This uses simple string matching. The orchestrator + LLM can do more
        sophisticated matching when needed.
        """
        # If step expects a specific software, check it
        if step.expected_software:
            if screen.software_detected.lower() != step.expected_software.lower():
                return False

        # Check if the success condition keywords appear in the screen description
        if step.success_condition:
            condition_lower = step.success_condition.lower()
            page_lower = screen.current_page.lower()
            elements_lower = " ".join(screen.relevant_ui_elements).lower()
            combined = f"{page_lower} {elements_lower}"

            # Simple keyword overlap check
            keywords = [w for w in condition_lower.split() if len(w) > 3]
            if keywords:
                matches = sum(1 for kw in keywords if kw in combined)
                return matches / len(keywords) >= 0.5

        return False

    def get_context_summary(self) -> str:
        """Return a text summary of workflow progress for the LLM prompt."""
        step = self.current_step
        if not step:
            return f"Workflow: {self._name} (not started)"

        completed = []
        for s in self._steps.values():
            if s.id == self._current_step_id:
                break
            completed.append(s.id)

        return (
            f"Workflow: {self._name}\n"
            f"Completed steps: {', '.join(completed) if completed else 'none'}\n"
            f"Current step: {step.id}\n"
            f"Instruction: {step.instruction}\n"
            f"Success condition: {step.success_condition}"
        )
