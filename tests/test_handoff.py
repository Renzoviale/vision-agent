"""Tests for the human handoff manager."""

import pytest

from src.config import Config
from src.handoff.manager import HandoffManager


@pytest.fixture
def config():
    return Config(
        anthropic_api_key="test",
        deepgram_api_key="test",
        cartesia_api_key="test",
        daily_api_key="test",
        slack_webhook_url="https://hooks.slack.com/test",
    )


@pytest.fixture
def manager(config):
    return HandoffManager(
        config=config,
        room_url="https://test.daily.co/room",
        attendee_name="Jane Doe",
        attendee_email="jane@example.com",
        company="Acme Inc",
    )


class TestKeywordDetection:
    def test_human_keyword(self, manager):
        assert manager.check_user_message("I want to talk to a human")

    def test_person_keyword(self, manager):
        assert manager.check_user_message("Can I speak with a real person?")

    def test_representative_keyword(self, manager):
        assert manager.check_user_message("Get me a representative please")

    def test_no_keyword(self, manager):
        assert not manager.check_user_message("How do I set up Puzzle?")

    def test_should_handoff_after_keyword(self, manager):
        assert not manager.should_handoff
        manager.check_user_message("Let me talk to a human")
        assert manager.should_handoff


class TestConfidenceTracking:
    def test_single_low_confidence(self, manager):
        assert not manager.record_low_confidence()
        assert not manager.should_handoff

    def test_consecutive_low_confidence_triggers(self, manager):
        manager.record_low_confidence()
        assert manager.record_low_confidence()
        assert manager.should_handoff

    def test_good_confidence_resets(self, manager):
        manager.record_low_confidence()
        manager.record_good_confidence()
        assert not manager.record_low_confidence()  # Reset, so only 1 now
        assert not manager.should_handoff


class TestStepFailure:
    def test_single_failure(self, manager):
        assert not manager.record_step_failure("login")

    def test_three_failures_triggers(self, manager):
        manager.record_step_failure("login")
        manager.record_step_failure("login")
        assert manager.record_step_failure("login")
        assert manager.should_handoff

    def test_success_resets_count(self, manager):
        manager.record_step_failure("login")
        manager.record_step_failure("login")
        manager.record_step_success("login")
        assert not manager.record_step_failure("login")  # Back to 1

    def test_different_steps_tracked_separately(self, manager):
        manager.record_step_failure("login")
        manager.record_step_failure("login")
        manager.record_step_failure("settings")
        assert not manager.should_handoff


class TestContextBuilding:
    def test_build_context(self, manager):
        manager.check_user_message("How do I log in?")
        manager.record_bot_response("Click the login button.")
        manager.check_user_message("I want a human please")

        ctx = manager.build_context(
            trigger_reason="User requested human",
            workflow_progress="Step 2 of 5",
        )

        assert ctx.attendee_name == "Jane Doe"
        assert ctx.attendee_email == "jane@example.com"
        assert ctx.company == "Acme Inc"
        assert ctx.room_url == "https://test.daily.co/room"
        assert "How do I log in?" in ctx.conversation_summary
        assert "User requested human" in ctx.trigger_reason


class TestHandoffMessage:
    def test_message_content(self, manager):
        msg = manager.get_handoff_message()
        assert "specialist" in msg.lower() or "team" in msg.lower()
        assert len(msg) > 20
