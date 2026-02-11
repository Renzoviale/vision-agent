"""Vision processor — captures screen share frames and analyzes them with Claude Vision."""

import asyncio
import base64
import io
import json
import logging
import time
from dataclasses import dataclass, field

import anthropic
import numpy as np
from PIL import Image

from pipecat.frames.frames import Frame, ImageRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from src.config import Config

logger = logging.getLogger(__name__)

VISION_PROMPT_TEMPLATE = """\
You are analyzing a user's screen during an onboarding call. Your job is to \
identify what software and page the user is currently viewing.

{workflow_context}

Analyze the screenshot and respond with ONLY a JSON object (no markdown):
{{
    "software_detected": "puzzle|rho|carta|gusto|quickbooks|browser|other|unknown",
    "current_page": "brief description of what page/screen is visible",
    "relevant_ui_elements": ["list", "of", "visible", "buttons", "fields", "menus"],
    "user_appears_stuck": false,
    "suggested_instruction": "what to tell the user next, or null if unclear"
}}
"""


@dataclass
class ScreenAnalysis:
    """Result of analyzing a screen frame."""

    software_detected: str = "unknown"
    current_page: str = ""
    relevant_ui_elements: list[str] = field(default_factory=list)
    user_appears_stuck: bool = False
    suggested_instruction: str | None = None
    timestamp: float = 0.0
    raw_json: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: dict) -> "ScreenAnalysis":
        return cls(
            software_detected=data.get("software_detected", "unknown"),
            current_page=data.get("current_page", ""),
            relevant_ui_elements=data.get("relevant_ui_elements", []),
            user_appears_stuck=data.get("user_appears_stuck", False),
            suggested_instruction=data.get("suggested_instruction"),
            timestamp=time.time(),
            raw_json=data,
        )


@dataclass
class ScreenAnalysisFrame(Frame):
    """Custom frame carrying screen analysis results through the pipeline."""

    analysis: ScreenAnalysis | None = None


class VisionProcessor(FrameProcessor):
    """Captures screen share frames and analyzes them with Claude Vision.

    - Subscribes to screen share video frames (ImageRawFrame)
    - Implements frame diffing to avoid redundant API calls
    - Resizes frames to optimal size for Claude Vision (≤1024x768)
    - Sends frames to Claude Vision API and emits ScreenAnalysisFrame
    """

    def __init__(self, config: Config, workflow_context: str = ""):
        super().__init__()
        self._client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        self._model = config.vision_model
        self._diff_threshold = config.vision_diff_threshold
        self._min_interval = 1.0 / config.vision_fps
        self._workflow_context = workflow_context

        self._last_frame_array: np.ndarray | None = None
        self._last_analysis_time: float = 0.0
        self._latest_analysis: ScreenAnalysis | None = None
        self._analysis_lock = asyncio.Lock()

    @property
    def latest_analysis(self) -> ScreenAnalysis | None:
        return self._latest_analysis

    def set_workflow_context(self, context: str) -> None:
        """Update the workflow context injected into vision prompts."""
        self._workflow_context = context

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, ImageRawFrame):
            await self._handle_image_frame(frame)
        else:
            await self.push_frame(frame, direction)

    async def _handle_image_frame(self, frame: ImageRawFrame) -> None:
        """Process an incoming screen share frame."""
        now = time.time()

        # Rate-limit: skip if too soon since last analysis
        if now - self._last_analysis_time < self._min_interval:
            return

        # Convert raw frame to numpy array for diffing
        try:
            image = Image.frombytes("RGB", (frame.size[0], frame.size[1]), frame.image)
            frame_array = np.array(image)
        except Exception:
            logger.warning("Failed to decode image frame", exc_info=True)
            return

        # Frame diffing: skip if screen hasn't changed enough
        if self._last_frame_array is not None:
            if not self._has_significant_change(frame_array):
                return

        self._last_frame_array = frame_array
        self._last_analysis_time = now

        # Resize to optimal Claude Vision size
        image = self._resize_for_vision(image)

        # Analyze in background to avoid blocking the pipeline
        async with self._analysis_lock:
            analysis = await self._analyze_screen(image)
            if analysis:
                self._latest_analysis = analysis
                await self.push_frame(ScreenAnalysisFrame(analysis=analysis))

    def _has_significant_change(self, new_frame: np.ndarray) -> bool:
        """Check if the screen has changed enough to warrant re-analysis."""
        if self._last_frame_array is None:
            return True

        # Resize both to small size for fast comparison
        old_small = Image.fromarray(self._last_frame_array).resize((160, 120))
        new_small = Image.fromarray(new_frame).resize((160, 120))

        old_arr = np.array(old_small, dtype=np.float32)
        new_arr = np.array(new_small, dtype=np.float32)

        # Mean absolute difference normalized to [0, 1]
        diff = np.mean(np.abs(old_arr - new_arr)) / 255.0
        return diff > self._diff_threshold

    def _resize_for_vision(self, image: Image.Image) -> Image.Image:
        """Resize image to ≤1024x768 for optimal Claude Vision processing."""
        max_w, max_h = 1024, 768
        w, h = image.size
        if w <= max_w and h <= max_h:
            return image
        scale = min(max_w / w, max_h / h)
        new_size = (int(w * scale), int(h * scale))
        return image.resize(new_size, Image.LANCZOS)

    async def _analyze_screen(self, image: Image.Image) -> ScreenAnalysis | None:
        """Send a screen frame to Claude Vision and parse the response."""
        # Encode image to base64 JPEG
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        b64_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

        prompt = VISION_PROMPT_TEMPLATE.format(
            workflow_context=(
                f"Current workflow context:\n{self._workflow_context}"
                if self._workflow_context
                else "No specific workflow active."
            )
        )

        try:
            response = await asyncio.to_thread(
                self._client.messages.create,
                model=self._model,
                max_tokens=512,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/jpeg",
                                    "data": b64_image,
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            )

            text = response.content[0].text.strip()
            # Strip markdown code fences if present
            if text.startswith("```"):
                text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text.rsplit("```", 1)[0]
            text = text.strip()

            data = json.loads(text)
            return ScreenAnalysis.from_json(data)

        except json.JSONDecodeError:
            logger.warning(f"Vision response was not valid JSON: {text[:200]}")
            return None
        except Exception:
            logger.error("Vision API call failed", exc_info=True)
            return None
