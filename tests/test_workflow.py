"""Tests for the workflow engine."""

from pathlib import Path

import pytest

from src.pipeline.vision import ScreenAnalysis
from src.workflows.engine import WorkflowEngine


PUZZLE_YAML = Path(__file__).parent.parent / "src" / "workflows" / "definitions" / "puzzle.yaml"


@pytest.fixture
def engine():
    e = WorkflowEngine()
    e.load_yaml(PUZZLE_YAML)
    return e


def make_screen(software: str = "unknown", page: str = "", elements: list[str] | None = None):
    return ScreenAnalysis(
        software_detected=software,
        current_page=page,
        relevant_ui_elements=elements or [],
    )


class TestWorkflowLoading:
    def test_load_puzzle_workflow(self, engine):
        assert engine.name == "puzzle_onboarding"
        assert engine.current_step is not None
        assert engine.current_step.id == "navigate_to_puzzle"
        assert not engine.is_complete

    def test_load_nonexistent_raises(self):
        e = WorkflowEngine()
        with pytest.raises(FileNotFoundError):
            e.load_yaml("nonexistent.yaml")


class TestWorkflowAdvancement:
    def test_no_match_stays_on_same_step(self, engine):
        screen = make_screen(software="unknown", page="google homepage")
        result = engine.advance(screen)
        assert result.current_step_id == "navigate_to_puzzle"
        assert not result.matched

    def test_match_advances_to_next_step(self, engine):
        screen = make_screen(software="puzzle", page="puzzle website is visible")
        result = engine.advance(screen)
        assert result.matched
        assert result.current_step_id == "login"

    def test_full_workflow_completion(self, engine):
        # Step 1: Navigate to Puzzle
        result = engine.advance(make_screen("puzzle", "puzzle website is visible"))
        assert result.matched
        assert result.current_step_id == "login"

        # Step 2: Login
        result = engine.advance(make_screen("puzzle", "user is logged in, dashboard visible"))
        assert result.matched
        assert result.current_step_id == "navigate_settings"

        # Step 3: Navigate to settings
        result = engine.advance(make_screen("puzzle", "settings page is visible"))
        assert result.matched
        assert result.current_step_id == "team_members"

        # Step 4: Team members
        result = engine.advance(
            make_screen("puzzle", "team members or access management page visible")
        )
        assert result.matched
        assert result.current_step_id == "invite_central"

        # Step 5: Invite Central
        result = engine.advance(make_screen("puzzle", "invitation sent confirmation visible"))
        assert result.matched
        assert result.current_step_id == "confirm_puzzle"

        # Step 6: Terminal
        assert engine.is_complete
        result = engine.advance(make_screen())
        assert result.is_complete

    def test_wrong_software_doesnt_advance(self, engine):
        screen = make_screen(software="rho", page="rho website is visible")
        result = engine.advance(screen)
        assert not result.matched
        assert result.current_step_id == "navigate_to_puzzle"


class TestContextSummary:
    def test_initial_summary(self, engine):
        summary = engine.get_context_summary()
        assert "puzzle_onboarding" in summary
        assert "navigate_to_puzzle" in summary

    def test_summary_after_advancement(self, engine):
        engine.advance(make_screen("puzzle", "puzzle website is visible"))
        summary = engine.get_context_summary()
        assert "login" in summary
        assert "navigate_to_puzzle" in summary  # Should appear in completed
