"""Human handoff manager — detects when the bot should escalate to a human."""

import logging
import re
import time
from dataclasses import dataclass, field

import httpx

from src.config import Config

logger = logging.getLogger(__name__)

# Phrases that trigger an immediate handoff
HANDOFF_KEYWORDS = [
    r"\bhuman\b",
    r"\bperson\b",
    r"\brepresentative\b",
    r"\bagent\b",
    r"\btalk to someone\b",
    r"\breal person\b",
    r"\bget me .* help\b",
    r"\bmanager\b",
    r"\bescalate\b",
]

HANDOFF_PATTERN = re.compile("|".join(HANDOFF_KEYWORDS), re.IGNORECASE)


@dataclass
class HandoffContext:
    """Context passed to the human agent during handoff."""

    attendee_name: str = ""
    attendee_email: str = ""
    company: str = ""
    room_url: str = ""
    conversation_summary: str = ""
    trigger_reason: str = ""
    workflow_progress: str = ""
    timestamp: str = ""


@dataclass
class HandoffManager:
    """Detects handoff triggers and notifies human agents."""

    config: Config
    room_url: str = ""
    attendee_name: str = ""
    attendee_email: str = ""
    company: str = ""

    # Internal state
    _consecutive_low_confidence: int = 0
    _step_failure_counts: dict[str, int] = field(default_factory=dict)
    _handoff_triggered: bool = False
    _conversation_history: list[str] = field(default_factory=list)

    LOW_CONFIDENCE_THRESHOLD: int = 2
    STEP_FAILURE_THRESHOLD: int = 3

    @property
    def should_handoff(self) -> bool:
        return self._handoff_triggered

    def check_user_message(self, text: str) -> bool:
        """Check if the user's message explicitly requests a human.

        Returns True if handoff should be triggered.
        """
        self._conversation_history.append(f"User: {text}")

        if HANDOFF_PATTERN.search(text):
            self._handoff_triggered = True
            logger.info(f"Handoff triggered by keyword: {text}")
            return True
        return False

    def record_bot_response(self, text: str) -> None:
        """Record a bot response for conversation history."""
        self._conversation_history.append(f"Bot: {text}")

    def record_low_confidence(self) -> bool:
        """Record that the bot had low confidence in its response.

        Returns True if the consecutive low-confidence threshold is exceeded.
        """
        self._consecutive_low_confidence += 1
        if self._consecutive_low_confidence >= self.LOW_CONFIDENCE_THRESHOLD:
            self._handoff_triggered = True
            logger.info(
                f"Handoff triggered: {self._consecutive_low_confidence} "
                "consecutive low-confidence responses"
            )
            return True
        return False

    def record_good_confidence(self) -> None:
        """Reset the consecutive low-confidence counter."""
        self._consecutive_low_confidence = 0

    def record_step_failure(self, step_id: str) -> bool:
        """Record that a workflow step failed to advance.

        Returns True if the step has failed too many times.
        """
        count = self._step_failure_counts.get(step_id, 0) + 1
        self._step_failure_counts[step_id] = count
        if count >= self.STEP_FAILURE_THRESHOLD:
            self._handoff_triggered = True
            logger.info(f"Handoff triggered: step '{step_id}' failed {count} times")
            return True
        return False

    def record_step_success(self, step_id: str) -> None:
        """Reset failure count for a step."""
        self._step_failure_counts.pop(step_id, None)

    def build_context(self, trigger_reason: str, workflow_progress: str = "") -> HandoffContext:
        """Build the context object to pass to a human agent."""
        # Summarize conversation (last 20 messages)
        recent = self._conversation_history[-20:]
        summary = "\n".join(recent)

        return HandoffContext(
            attendee_name=self.attendee_name,
            attendee_email=self.attendee_email,
            company=self.company,
            room_url=self.room_url,
            conversation_summary=summary,
            trigger_reason=trigger_reason,
            workflow_progress=workflow_progress,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        )

    async def notify_human(self, context: HandoffContext) -> bool:
        """Send a Slack notification to the human support team.

        Returns True if notification was sent successfully.
        """
        webhook_url = self.config.slack_webhook_url
        if not webhook_url:
            logger.warning("No Slack webhook URL configured — cannot notify human team")
            return False

        message = {
            "text": f"Handoff requested for {context.attendee_name}",
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": "Onboarding Handoff Request",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Customer:*\n{context.attendee_name}"},
                        {"type": "mrkdwn", "text": f"*Email:*\n{context.attendee_email}"},
                        {"type": "mrkdwn", "text": f"*Company:*\n{context.company}"},
                        {"type": "mrkdwn", "text": f"*Reason:*\n{context.trigger_reason}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Room URL:*\n{context.room_url}",
                    },
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"*Conversation Summary:*\n```{context.conversation_summary[-500:]}```"
                        ),
                    },
                },
            ],
        }

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(webhook_url, json=message)
                resp.raise_for_status()
            logger.info("Slack handoff notification sent")
            return True
        except Exception:
            logger.error("Failed to send Slack notification", exc_info=True)
            return False

    def get_handoff_message(self) -> str:
        """Return the message the bot should say to the user during handoff."""
        return (
            "I'm going to connect you with a specialist from our team who "
            "can help with this part. They'll join the call shortly. "
            "Thank you for your patience!"
        )
