"""
datasets.py — local OXE-AugE dataset registry for cross-embodiment OpenVLA-OFT.

Every local dataset stores ALL 8 robot augmentations per frame simultaneously:
  kinova3 | widowX | sawyer | ur5e | jaco | kuka_iiwa | xarm7 | google_robot

Each training sample is drawn from ONE (dataset × robot) combination, giving us
8× the unique (image, instruction, action) triples from the same raw episodes.

Layout on disk
--------------
data/lerobot/
  oxe-auge/
    austin_buds_dataset_augmented/       ← 50 ep, 34 k frames  [DOWNLOADED]
    nyu_franka_play_dataset_val_augmented/ ← 91 ep, 10 k frames  [DOWNLOADED]
    berkeley_autolab_ur5_augmented/      ← placeholder (empty)
    bridge_augmented/                    ← placeholder (empty)
    fractal20220817_data_augmented/      ← placeholder (empty)
    jaco_play_augmented/                 ← placeholder (empty)
    kuka_augmented/                      ← placeholder (empty)
    language_table_augmented/            ← placeholder (empty)
    ... (15 total placeholders)

Robot families
--------------
"Families" group source datasets by the robot that originally collected them.
Each family contributes equally to training via WeightedRandomSampler,
regardless of how many episodes that family has on disk.

  Family          Source dataset(s)                  Target robots trained
  ──────────────────────────────────────────────────────────────────────────
  franka          nyu_franka_play_dataset_val          all 8
  sawyer          austin_buds_dataset                  all 8
  ur5             berkeley_autolab_ur5  (placeholder)  all 8
  widowx/bridge   bridge                (placeholder)  all 8
  jaco            jaco_play             (placeholder)  all 8
  kuka            kuka                  (placeholder)  all 8
  google_robot    fractal20220817_data  (placeholder)  all 8
  xarm/lang_tbl   language_table        (placeholder)  all 8
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
LOCAL_ROOT: Path = Path(__file__).parent.parent / "data" / "lerobot"

# ---------------------------------------------------------------------------
# The 8 augmented target robots present in every local dataset.
# key  = column suffix used in LeRobot feature names
# value = human-readable name embedded in VLA prompts
# ---------------------------------------------------------------------------
AUGMENTED_ROBOTS: dict[str, str] = {
    "kinova3":      "Kinova Gen3",
    "widowX":       "WidowX",
    "sawyer":       "Sawyer",
    "ur5e":         "UR5e",
    "jaco":         "Jaco",
    "kuka_iiwa":    "KUKA iiwa",
    "xarm7":        "xArm7",
    "google_robot": "Google Robot",
}

# ---------------------------------------------------------------------------
# Local dataset specs
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class LocalDatasetSpec:
    repo_id: str               # HF-style: "oxe-auge/austin_buds_dataset_augmented"
    family: str                # source-robot family label — used for balanced sampling
    max_episodes: Optional[int] = None  # None → use all episodes on disk


# Active (downloaded) datasets — used immediately.
ACTIVE_DATASETS: list[LocalDatasetSpec] = [
    LocalDatasetSpec(
        "oxe-auge/austin_buds_dataset_augmented",
        family="sawyer",
    ),
    LocalDatasetSpec(
        "oxe-auge/nyu_franka_play_dataset_val_augmented",
        family="franka",
    ),
]

# Placeholder datasets — dirs exist but data not yet downloaded.
# Add repo_id here once downloaded; they will be picked up automatically.
PLACEHOLDER_DATASETS: list[LocalDatasetSpec] = [
    LocalDatasetSpec("oxe-auge/berkeley_autolab_ur5_augmented",              family="ur5"),
    LocalDatasetSpec("oxe-auge/bridge_augmented",                            family="widowx"),
    LocalDatasetSpec("oxe-auge/columbia_cairlab_pusht_real_augmented",       family="xarm"),
    LocalDatasetSpec("oxe-auge/fractal20220817_data_augmented",              family="google_robot"),
    LocalDatasetSpec("oxe-auge/jaco_play_augmented",                         family="jaco"),
    LocalDatasetSpec("oxe-auge/kuka_augmented",                              family="kuka"),
    LocalDatasetSpec("oxe-auge/language_table_augmented",                    family="xarm_sim",
                     max_episodes=2_000),  # simulation; cap when downloaded
    LocalDatasetSpec("oxe-auge/nyu_door_opening_surprising_effectiveness_augmented", family="xarm"),
    LocalDatasetSpec("oxe-auge/nyu_franka_play_dataset_augmented",           family="franka"),
    LocalDatasetSpec("oxe-auge/roboturk_augmented",                          family="sawyer"),
    LocalDatasetSpec("oxe-auge/stanford_hydra_dataset_augmented",            family="franka"),
    LocalDatasetSpec("oxe-auge/taco_play_augmented",                         family="franka"),
    LocalDatasetSpec("oxe-auge/toto_augmented",                              family="franka"),
    LocalDatasetSpec("oxe-auge/viola_augmented",                             family="franka"),
    LocalDatasetSpec("oxe-auge/berkeley_cable_routing_augmented",            family="xarm"),
]
