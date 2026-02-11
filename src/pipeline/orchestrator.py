"""Orchestrator — merges vision analysis + user speech into unified context for the LLM."""

import logging
import time

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from src.pipeline.vision import ScreenAnalysis, ScreenAnalysisFrame
from src.workflows.engine import WorkflowEngine, StepResult

logger = logging.getLogger(__name__)


class Orchestrator(FrameProcessor):
    """Combines screen analysis and user speech to produce context-aware guidance.

    Sits in the pipeline and:
    1. Collects ScreenAnalysisFrame from the vision processor
    2. When a TranscriptionFrame arrives (user spoke), enriches the LLM context
       with the latest screen state + workflow progress
    3. Pushes the enriched transcription downstream to the LLM
    """

    def __init__(self, workflow_engine: WorkflowEngine | None = None):
        super().__init__()
        self._latest_screen: ScreenAnalysis | None = None
        self._workflow = workflow_engine
        self._last_step_result: StepResult | None = None

    @property
    def latest_screen(self) -> ScreenAnalysis | None:
        return self._latest_screen

    def get_screen_context(self) -> str:
        """Return a text summary of the current screen state for the LLM."""
        if not self._latest_screen:
            return "No screen share is active. Ask the user to share their screen."

        analysis = self._latest_screen
        age = time.time() - analysis.timestamp
        freshness = "current" if age < 5 else f"{int(age)}s ago"

        parts = [
            f"[Screen State — {freshness}]",
            f"Software: {analysis.software_detected}",
            f"Page: {analysis.current_page}",
        ]
        if analysis.relevant_ui_elements:
            parts.append(f"Visible elements: {', '.join(analysis.relevant_ui_elements)}")
        if analysis.user_appears_stuck:
            parts.append("Note: The user appears to be stuck or confused.")

        # Add workflow context
        if self._last_step_result:
            sr = self._last_step_result
            parts.append(f"\n[Workflow Progress]")
            parts.append(f"Current step: {sr.current_step_id}")
            if sr.instruction:
                parts.append(f"Expected action: {sr.instruction}")
            if sr.matched:
                parts.append("Status: Step completed, ready for next instruction.")
            else:
                parts.append("Status: Waiting for user to complete this step.")

        return "\n".join(parts)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, ScreenAnalysisFrame):
            # Update our screen state — don't push this frame further
            self._latest_screen = frame.analysis
            logger.info(
                f"Screen update: {frame.analysis.software_detected} — "
                f"{frame.analysis.current_page}"
            )

            # Advance workflow if active
            if self._workflow and frame.analysis:
                self._last_step_result = self._workflow.advance(frame.analysis)
                if self._last_step_result and self._last_step_result.matched:
                    logger.info(
                        f"Workflow step completed: {self._last_step_result.current_step_id}"
                    )
            return

        # All other frames pass through
        await self.push_frame(frame, direction)
