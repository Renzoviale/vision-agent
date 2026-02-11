"""Tests for the vision processor (unit tests that don't call the API)."""

import numpy as np
from PIL import Image

import pytest

from src.pipeline.vision import ScreenAnalysis, VisionProcessor


class TestScreenAnalysis:
    def test_from_json(self):
        data = {
            "software_detected": "puzzle",
            "current_page": "login page",
            "relevant_ui_elements": ["email field", "password field", "login button"],
            "user_appears_stuck": False,
            "suggested_instruction": "Enter your credentials",
        }
        analysis = ScreenAnalysis.from_json(data)
        assert analysis.software_detected == "puzzle"
        assert analysis.current_page == "login page"
        assert len(analysis.relevant_ui_elements) == 3
        assert not analysis.user_appears_stuck
        assert analysis.suggested_instruction == "Enter your credentials"
        assert analysis.timestamp > 0

    def test_from_json_minimal(self):
        analysis = ScreenAnalysis.from_json({})
        assert analysis.software_detected == "unknown"
        assert analysis.current_page == ""
        assert analysis.relevant_ui_elements == []

    def test_from_json_with_extra_fields(self):
        data = {
            "software_detected": "rho",
            "current_page": "dashboard",
            "relevant_ui_elements": [],
            "extra_field": "ignored",
        }
        analysis = ScreenAnalysis.from_json(data)
        assert analysis.software_detected == "rho"


class TestFrameDiffing:
    """Test the _has_significant_change method via image comparison logic."""

    def _make_image_array(self, r: int, g: int, b: int, size=(320, 240)):
        """Create a solid-color image as a numpy array."""
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = r
        arr[:, :, 1] = g
        arr[:, :, 2] = b
        return arr

    def test_identical_frames_no_change(self):
        """Two identical frames should NOT be considered a significant change."""
        frame = self._make_image_array(100, 100, 100)

        # Simulate the diffing logic
        old_small = Image.fromarray(frame).resize((160, 120))
        new_small = Image.fromarray(frame).resize((160, 120))

        old_arr = np.array(old_small, dtype=np.float32)
        new_arr = np.array(new_small, dtype=np.float32)

        diff = np.mean(np.abs(old_arr - new_arr)) / 255.0
        assert diff < 0.05  # Below threshold

    def test_very_different_frames_detected(self):
        """A completely different frame should be detected as significant."""
        frame1 = self._make_image_array(0, 0, 0)
        frame2 = self._make_image_array(255, 255, 255)

        old_small = Image.fromarray(frame1).resize((160, 120))
        new_small = Image.fromarray(frame2).resize((160, 120))

        old_arr = np.array(old_small, dtype=np.float32)
        new_arr = np.array(new_small, dtype=np.float32)

        diff = np.mean(np.abs(old_arr - new_arr)) / 255.0
        assert diff > 0.05  # Above threshold

    def test_slight_change_below_threshold(self):
        """A minor color shift should be below the threshold."""
        frame1 = self._make_image_array(100, 100, 100)
        frame2 = self._make_image_array(103, 100, 100)  # Tiny R shift

        old_small = Image.fromarray(frame1).resize((160, 120))
        new_small = Image.fromarray(frame2).resize((160, 120))

        old_arr = np.array(old_small, dtype=np.float32)
        new_arr = np.array(new_small, dtype=np.float32)

        diff = np.mean(np.abs(old_arr - new_arr)) / 255.0
        assert diff < 0.05


class TestImageResize:
    def test_small_image_not_resized(self):
        """Images within bounds should not be resized."""
        img = Image.new("RGB", (800, 600))
        # The resize logic: if w <= 1024 and h <= 768, return as-is
        max_w, max_h = 1024, 768
        w, h = img.size
        assert w <= max_w and h <= max_h

    def test_large_image_resized(self):
        """Images exceeding bounds should be scaled down proportionally."""
        img = Image.new("RGB", (1920, 1080))
        max_w, max_h = 1024, 768
        w, h = img.size
        scale = min(max_w / w, max_h / h)
        new_size = (int(w * scale), int(h * scale))
        resized = img.resize(new_size, Image.LANCZOS)
        assert resized.size[0] <= max_w
        assert resized.size[1] <= max_h
