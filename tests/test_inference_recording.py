"""Tests for inference episode recording."""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inference_recording import InferenceEpisodeRecorder, next_episode_index


class TestInferenceRecording(unittest.TestCase):
    def test_next_episode_index_empty(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(next_episode_index(d), 0)

    def test_next_episode_index_after_episode(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "episode_000005"))
            self.assertEqual(next_episode_index(d), 6)

    def test_finalize_writes_npz(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            r = InferenceEpisodeRecorder(
                d,
                episode_index=0,
                instruction="test",
                prompt="p",
                rate_hz=8.0,
            )
            img = Image.new("RGB", (32, 24), color=(1, 2, 3))
            a = np.arange(7, dtype=np.float32)
            z = np.zeros(7, dtype=np.float32)
            r.append_step(img, a, predicted_ee_pose=z)
            r.append_step(img, a + 1, predicted_ee_pose=z + 1)
            out = r.finalize()
            self.assertTrue((out / "images" / "frame_000000.png").is_file())
            self.assertTrue((out / "actions.npz").is_file())
            data = np.load(out / "actions.npz")
            self.assertEqual(data["action"].shape, (2, 7))
            st = np.load(out / "state.npz")
            self.assertEqual(st["predicted_ee_pose"].shape, (2, 7))


if __name__ == "__main__":
    unittest.main()
