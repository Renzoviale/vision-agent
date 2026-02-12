"""Conversation processor that injects RAG + screen context into the LLM prompt."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pipecat.frames.frames import (
    Frame,
    LLMMessagesFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from src.knowledge.rag import KnowledgeBase

if TYPE_CHECKING:
    from src.pipeline.orchestrator import Orchestrator

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an AI onboarding assistant for Central, a bookkeeping, HR, and tax \
service for startups. You are on a live video call helping a customer set up \
their software accounts and grant Central the appropriate access.

Your personality:
- Warm, professional, and patient
- Speak in short, clear sentences (this is a voice call, not text)
- Guide one step at a time — don't overwhelm with multiple instructions
- Confirm each step before moving on
- If the user seems confused, offer to slow down or clarify

Your job:
- Walk the user through onboarding their software (Puzzle, Rho, Carta, etc.)
- Help them grant Central team access (invite central-team@central.com)
- Answer any questions about Central's services
- If you don't know something, say so and offer to connect them with a human

Screen awareness:
- You can see the user's shared screen in real-time
- Use the [Screen State] information below to give context-aware guidance
- If the screen shows they completed a step, acknowledge it and move to the next
- If the screen shows they're on the wrong page, gently redirect them

Important:
- Keep responses under 2-3 sentences for voice delivery
- Never make up information about pricing or policies
- If the user asks something outside your knowledge, acknowledge it honestly
"""


class ConversationProcessor(FrameProcessor):
    """Enriches LLM context with RAG results and live screen state.

    This processor sits between the orchestrator and the LLM. When it sees a
    transcription frame, it:
    1. Queries the knowledge base for relevant context
    2. Reads the latest screen state from the orchestrator
    3. Updates the system prompt with both sources of context
    """

    def __init__(
        self,
        knowledge_base: KnowledgeBase | None = None,
        orchestrator: Orchestrator | None = None,
    ):
        super().__init__()
        self._kb = knowledge_base
        self._orchestrator = orchestrator
        self._rag_context: str = ""
        self._conversation_history: list[dict] = []
        self._extra_context: str = ""

    def get_system_prompt(self, extra_context: str = "") -> str:
        """Return the full system prompt with RAG, screen, and extra context."""
        parts = [SYSTEM_PROMPT]

        if extra_context:
            parts.append(f"\nSession info: {extra_context}")

        # Live screen context from orchestrator
        if self._orchestrator:
            screen_ctx = self._orchestrator.get_screen_context()
            parts.append(f"\n{screen_ctx}")

        # RAG context from knowledge base
        if self._rag_context:
            parts.append(
                "\nRelevant knowledge base context (use this to answer the "
                "user's question if applicable):\n"
                f"{self._rag_context}"
            )

        return "\n".join(parts)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            logger.info(f"User: {frame.text}")

            # Update RAG context
            if self._kb:
                chunks = self._kb.retrieve(frame.text, top_k=3)
                if chunks:
                    self._rag_context = "\n---\n".join(chunks)
                    logger.debug(f"RAG context updated: {len(chunks)} chunks")
                else:
                    self._rag_context = ""

            # Add user message to conversation history
            self._conversation_history.append({"role": "user", "content": frame.text})

            # Build full messages for the LLM
            messages = [
                {
                    "role": "user",
                    "content": self.get_system_prompt(extra_context=self._extra_context),
                },
                *self._conversation_history,
            ]

            # Push as LLMMessagesFrame so the LLM actually processes it
            await self.push_frame(LLMMessagesFrame(messages), direction)
            return

        await self.push_frame(frame, direction)
