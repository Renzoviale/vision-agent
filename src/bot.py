"""Main entry point — Pipecat voice bot pipeline with full integration.

Usage:
    python -m src.bot --room-url https://your-org.daily.co/room-name [--token TOKEN]

    With session context (used by webhook handler):
    python -m src.bot --room-url URL --software puzzle,rho --attendee-name "Jane" \
        --attendee-email "jane@acme.com" --company "Acme Inc"
"""

import argparse
import asyncio
import logging
from dataclasses import dataclass

from pipecat.frames.frames import Frame, LLMFullResponseEndFrame, LLMMessagesFrame, LLMTextFrame, TranscriptionFrame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.anthropic import AnthropicLLMService
from pipecat.services.cartesia import CartesiaTTSService
from pipecat.services.deepgram import DeepgramSTTService
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.transports.services.daily import DailyParams, DailyTransport

from src.config import load_config
from src.handoff.manager import HandoffManager
from src.knowledge.rag import KnowledgeBase
from src.pipeline.conversation import ConversationProcessor
from src.pipeline.orchestrator import Orchestrator
from src.pipeline.vision import VisionProcessor
from src.workflows.base import get_workflow_path, list_available_workflows
from src.workflows.engine import WorkflowEngine

logger = logging.getLogger(__name__)


@dataclass
class SessionContext:
    """Metadata about the current onboarding session."""

    software_to_setup: list[str] | None = None
    attendee_name: str = ""
    attendee_email: str = ""
    company: str = ""


class HandoffCheckProcessor(FrameProcessor):
    """Checks user transcriptions for handoff triggers and step failures.

    Sits in the pipeline after STT. If a handoff is triggered, it injects
    a handoff message into the conversation instead of continuing normally.
    """

    def __init__(
        self,
        handoff_manager: HandoffManager,
        orchestrator: Orchestrator,
        workflow_engine: WorkflowEngine | None,
    ):
        super().__init__()
        self._handoff = handoff_manager
        self._orchestrator = orchestrator
        self._workflow = workflow_engine
        self._handoff_announced = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            # Check for explicit handoff request
            if self._handoff.check_user_message(frame.text):
                await self._trigger_handoff("User requested a human agent")
                return

            # Check for step failures (same step stuck too long)
            if self._workflow and self._workflow.current_step:
                step = self._workflow.current_step
                last_result = self._orchestrator._last_step_result
                if last_result and not last_result.matched and not last_result.is_complete:
                    if self._handoff.record_step_failure(step.id):
                        await self._trigger_handoff(
                            f"Stuck on step '{step.id}' after multiple attempts"
                        )
                        return
                elif last_result and last_result.matched:
                    self._handoff.record_step_success(
                        last_result.current_step_id
                    )

        # Pass frame through if no handoff
        await self.push_frame(frame, direction)

    async def _trigger_handoff(self, reason: str) -> None:
        """Announce handoff to user and notify human team."""
        if self._handoff_announced:
            return
        self._handoff_announced = True

        logger.info(f"Handoff triggered: {reason}")

        # Build context and notify
        workflow_progress = (
            self._workflow.get_context_summary() if self._workflow else ""
        )
        context = self._handoff.build_context(reason, workflow_progress)
        await self._handoff.notify_human(context)

        # Inject the handoff message as an LLM response so it gets spoken via TTS
        handoff_msg = self._handoff.get_handoff_message()
        await self.push_frame(TextFrame(text=handoff_msg))


class AssistantResponseCollector(FrameProcessor):
    """Collects LLM response text and updates conversation history."""

    def __init__(self, conversation: ConversationProcessor):
        super().__init__()
        self._conversation = conversation
        self._current_response = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMTextFrame):
            self._current_response += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._current_response.strip():
                self._conversation._conversation_history.append(
                    {"role": "assistant", "content": self._current_response.strip()}
                )
                logger.debug(f"Assistant response recorded: {self._current_response[:80]}...")
                self._current_response = ""

        await self.push_frame(frame, direction)


async def run_bot(
    room_url: str,
    token: str | None = None,
    session: SessionContext | None = None,
) -> None:
    config = load_config()
    session = session or SessionContext()

    # --- Knowledge base ---
    kb = KnowledgeBase(config)
    if kb.count == 0:
        logger.warning(
            "Knowledge base is empty. Run `python -m src.knowledge.ingest` first."
        )

    # --- Workflow engine ---
    workflow_engine: WorkflowEngine | None = None
    software_list = session.software_to_setup or []

    if software_list:
        # Load the first workflow; multi-software chaining can be added later
        first_software = software_list[0].strip().lower()
        available = list_available_workflows()
        if first_software in available:
            workflow_engine = WorkflowEngine()
            workflow_engine.load_yaml(get_workflow_path(first_software))
            logger.info(f"Loaded workflow: {first_software}")
        else:
            logger.warning(
                f"No workflow definition for '{first_software}'. "
                f"Available: {available}"
            )

    # --- Processors ---
    orchestrator = Orchestrator(workflow_engine=workflow_engine)
    conversation = ConversationProcessor(
        knowledge_base=kb,
        orchestrator=orchestrator,
    )
    vision = VisionProcessor(
        config=config,
        workflow_context=(
            workflow_engine.get_context_summary() if workflow_engine else ""
        ),
    )

    # --- Handoff manager ---
    handoff_manager = HandoffManager(
        config=config,
        room_url=room_url,
        attendee_name=session.attendee_name,
        attendee_email=session.attendee_email,
        company=session.company,
    )
    handoff_check = HandoffCheckProcessor(
        handoff_manager=handoff_manager,
        orchestrator=orchestrator,
        workflow_engine=workflow_engine,
    )

    # --- Services ---
    stt = DeepgramSTTService(
        api_key=config.deepgram_api_key,
        model=config.stt_model,
    )

    llm = AnthropicLLMService(
        api_key=config.anthropic_api_key,
        model=config.llm_model,
    )

    tts = CartesiaTTSService(
        api_key=config.cartesia_api_key,
        voice_id=config.tts_voice,
    )

    # --- Transport ---
    transport = DailyTransport(
        room_url,
        token,
        "Onboarding Agent",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    # --- Context ---
    # Build a personalized greeting based on session info
    greeting_context = ""
    if session.attendee_name:
        greeting_context += f"The customer's name is {session.attendee_name}. "
    if session.company:
        greeting_context += f"Their company is {session.company}. "
    if software_list:
        greeting_context += (
            f"Today we're setting up: {', '.join(software_list)}. "
        )

    conversation._extra_context = greeting_context

    messages = [
        {
            "role": "user",
            "content": conversation.get_system_prompt(extra_context=greeting_context),
        },
    ]

    # --- Pipeline ---
    #
    # The full pipeline processes two types of input from the transport:
    #
    #   Audio:  transport.input() → STT → handoff_check → orchestrator
    #           → conversation → LLM → TTS → transport.output()
    #
    #   Video:  transport.input() → vision → orchestrator (absorbs ScreenAnalysisFrame)
    #
    # The orchestrator absorbs ScreenAnalysisFrames (doesn't push them further)
    # and lets TranscriptionFrames pass through with enriched context.
    # The conversation processor dynamically builds the system prompt using
    # screen state from the orchestrator + RAG context from the knowledge base.
    #
    response_collector = AssistantResponseCollector(conversation)

    pipeline = Pipeline(
        [
            transport.input(),      # Audio + video frames from participant
            stt,                    # Audio → TranscriptionFrame
            vision,                 # ImageRawFrame → ScreenAnalysisFrame (passes others through)
            orchestrator,           # Absorbs ScreenAnalysisFrame, passes TranscriptionFrame
            handoff_check,          # Checks for handoff triggers on transcriptions
            conversation,           # Enriches context with RAG + screen state
            llm,                    # Generates response
            response_collector,     # Records assistant responses in conversation history
            tts,                    # Converts response to speech
            transport.output(),     # Sends audio back to participant
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
        ),
    )

    # --- Events ---
    @transport.event_handler("on_first_participant_joined")
    async def on_first_participant_joined(transport_ref, participant):
        participant_name = participant.get("user_name", "Unknown")
        participant_id = participant.get("id", "")
        logger.info(f"Participant joined: {participant_name} ({participant_id})")

        # TODO: Re-enable screen share once _video_queue bug is fixed
        # try:
        #     await transport_ref.capture_participant_video(
        #         participant_id, video_source="screenVideo"
        #     )
        #     logger.info(f"Subscribed to screen share for {participant_name}")
        # except Exception:
        #     logger.debug("Screen share subscription not available yet", exc_info=True)

        # Trigger initial greeting from the LLM
        await task.queue_frames([LLMMessagesFrame(messages)])

    @transport.event_handler("on_participant_left")
    async def on_participant_left(transport_ref, participant, reason):
        logger.info(f"Participant left: {reason}")
        await task.cancel()

    # Keep vision processor's workflow context in sync
    if workflow_engine:
        original_advance = workflow_engine.advance

        def _advance_and_sync(screen):
            result = original_advance(screen)
            vision.set_workflow_context(workflow_engine.get_context_summary())
            return result

        workflow_engine.advance = _advance_and_sync

    # --- Run ---
    runner = PipelineRunner()
    await runner.run(task)


def main():
    parser = argparse.ArgumentParser(description="Run the onboarding voice agent")
    parser.add_argument("--room-url", required=True, help="Daily room URL")
    parser.add_argument("--token", default=None, help="Daily meeting token")
    parser.add_argument(
        "--software",
        default=None,
        help="Comma-separated list of software to set up (e.g., puzzle,rho)",
    )
    parser.add_argument("--attendee-name", default="", help="Customer name")
    parser.add_argument("--attendee-email", default="", help="Customer email")
    parser.add_argument("--company", default="", help="Customer company")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    session = SessionContext(
        software_to_setup=args.software.split(",") if args.software else None,
        attendee_name=args.attendee_name,
        attendee_email=args.attendee_email,
        company=args.company,
    )

    asyncio.run(run_bot(args.room_url, args.token, session))


if __name__ == "__main__":
    main()
