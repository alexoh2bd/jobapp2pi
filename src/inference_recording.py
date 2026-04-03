"""
Save inference-time image + action trajectories in a LeRobot-friendly layout.

Directory layout (one folder per episode)::

    <record_root>/
      episode_000042/
        meta.json              # instruction, rate, checkpoint hint, frame count
        images/
          frame_000000.png
          frame_000001.png
          ...
        actions.npz            # action: (T, 7) float32 — delta EE + gripper
        timestamps.npz         # optional: t_wall_sec per frame (monotonic)

Compatible with downstream conversion to LeRobot datasets (parquet + video)
or RLDS (episode / steps structure).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from PIL import Image


ACTION_NAMES = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper")


@dataclass
class EpisodeMeta:
    episode_index: int
    instruction: str
    prompt: str
    rate_hz: float
    action_dim: int
    action_names: tuple
    num_frames: int = 0
    checkpoint_dir: Optional[str] = None
    extra: Optional[dict] = None

    def to_json_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["action_names"] = list(self.action_names)
        d["lerobot"] = {
            "observation_images_key": "observation.images.camera",
            "action_key": "action",
            "notes": "Images are RGB PNG per step; action is 7-DoF delta (training semantics).",
        }
        if self.extra:
            d["extra"] = self.extra
        return d


class InferenceEpisodeRecorder:
    """Collect images on disk and actions in memory; flush ``actions.npz`` on close."""

    def __init__(
        self,
        record_root: Path | str,
        *,
        episode_index: int = 0,
        instruction: str = "",
        prompt: str = "",
        rate_hz: float = 8.0,
        checkpoint_dir: Optional[str] = None,
        extra: Optional[dict] = None,
    ) -> None:
        self.root = Path(record_root)
        self.episode_dir = self.root / f"episode_{episode_index:06d}"
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self._img_dir = self.episode_dir / "images"
        self._img_dir.mkdir(exist_ok=True)

        self._meta = EpisodeMeta(
            episode_index=episode_index,
            instruction=instruction,
            prompt=prompt,
            rate_hz=rate_hz,
            action_dim=7,
            action_names=ACTION_NAMES,
            checkpoint_dir=checkpoint_dir,
            extra=extra,
        )
        self._actions: List[np.ndarray] = []
        self._poses: List[np.ndarray] = []
        self._record_pose: bool = False
        self._t0 = time.perf_counter()
        self._timestamps: List[float] = []

    @property
    def episode_path(self) -> Path:
        return self.episode_dir

    def append_step(
        self,
        pil_image: Image.Image,
        action_delta: np.ndarray,
        *,
        predicted_ee_pose: Optional[np.ndarray] = None,
        wall_time_sec: Optional[float] = None,
    ) -> None:
        """Save one RGB frame and record the 7-DoF delta action."""
        idx = len(self._actions)
        frame_path = self._img_dir / f"frame_{idx:06d}.png"
        rgb = pil_image.convert("RGB")
        rgb.save(frame_path)

        a = np.asarray(action_delta, dtype=np.float32).reshape(7)
        self._actions.append(a)
        if predicted_ee_pose is not None:
            self._record_pose = True
            self._poses.append(
                np.asarray(predicted_ee_pose, dtype=np.float32).reshape(7)
            )
        self._timestamps.append(
            float(wall_time_sec)
            if wall_time_sec is not None
            else (time.perf_counter() - self._t0)
        )
        self._meta.num_frames = len(self._actions)

    def finalize(self) -> Path:
        """Write ``meta.json``, ``actions.npz``, ``timestamps.npz``."""
        self._meta.num_frames = len(self._actions)
        meta_path = self.episode_dir / "meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._meta.to_json_dict(), f, indent=2)

        if self._actions:
            stacked = np.stack(self._actions, axis=0)
            ts = np.array(self._timestamps, dtype=np.float64)
            np.savez_compressed(
                self.episode_dir / "actions.npz",
                action=stacked,
            )
            np.savez_compressed(
                self.episode_dir / "timestamps.npz",
                timestamp=ts,
            )
            if self._record_pose and len(self._poses) == len(self._actions):
                np.savez_compressed(
                    self.episode_dir / "state.npz",
                    predicted_ee_pose=np.stack(self._poses, axis=0),
                )
        return self.episode_dir

    def close(self) -> Path:
        return self.finalize()


def next_episode_index(record_root: Path | str) -> int:
    """First free episode index under ``record_root`` (max existing + 1)."""
    root = Path(record_root)
    if not root.is_dir():
        return 0
    best = -1
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith("episode_"):
            try:
                n = int(p.name.replace("episode_", ""))
                best = max(best, n)
            except ValueError:
                continue
    return best + 1
