"""
OpenVLA-OFT cross-embodiment fine-tuning via local OXE-AugE datasets.

Pipeline
--------
1. Load all locally-downloaded OXE-AugE datasets from ./data/lerobot/.
   Each dataset stores 8 robot augmentations per frame simultaneously:
     kinova3 | widowX | sawyer | ur5e | jaco | kuka_iiwa | xarm7 | google_robot
   → every episode yields 8× training triples, one per target robot.
2. Use WeightedRandomSampler to give equal weight to each source-robot FAMILY
   regardless of how many episodes that family has on disk.
3. Fine-tune OpenVLA-OFT with LoRA (rank=32, all-linear, lr=5e-4, 25k steps).
4. Pair indices are cached to ./data/pair_cache/ so the dataset builds in
   seconds on subsequent runs.

Action space: 7-DoF Cartesian delta [dx, dy, dz, drx, dry, drz, gripper]
  - xyz:     ee_pose[t+1, :3] - ee_pose[t, :3]
  - rot:     imaginary part of canonical(q_next × q_cur⁻¹) with w ≥ 0 (matches pose_kinematics)
  - gripper: joints[t, -1] normalised to [-1, 1]

Usage (single GPU):
    python embody.py

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=8 embody.py --batch_size 2 --grad_accum 4
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import warnings
from typing import List, Optional

# TensorFlow is imported transitively (e.g. lerobot → datasets / rlds). Quiet startup spam.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

warnings.filterwarnings(
    "ignore",
    message=".*resume_download.*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=".*Flash Attention 2\\.0.*",
    category=UserWarning,
)

import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

# ---------------------------------------------------------------------------
# Dataset registry — imported from datasets.py (file-path load avoids clash
# with the HuggingFace `datasets` library that lerobot imports transitively).
# ---------------------------------------------------------------------------
import importlib.util as _ilu, sys as _sys
_ds_path = os.path.join(os.path.dirname(__file__), "data_registry.py")
_spec_mod = _ilu.spec_from_file_location("_robot_datasets", _ds_path)
_robot_datasets = _ilu.module_from_spec(_spec_mod)           # type: ignore[arg-type]
_sys.modules[_spec_mod.name] = _robot_datasets               # must register before exec
_spec_mod.loader.exec_module(_robot_datasets)                # type: ignore[union-attr]
LocalDatasetSpec  = _robot_datasets.LocalDatasetSpec
ACTIVE_DATASETS   = _robot_datasets.ACTIVE_DATASETS
AUGMENTED_ROBOTS  = _robot_datasets.AUGMENTED_ROBOTS    # dict[robot_key → display_name]
LOCAL_ROOT        = _robot_datasets.LOCAL_ROOT

from openvla_shared import ACTION_DIM, ContinuousActionHead


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class TrainConfig:
    # Model
    model_id: str = "openvla/openvla-7b"

    # LoRA — matches OXE-AugE paper: rank=32, all-linear layers
    lora_rank: int = 32
    lora_alpha: int = 64        # 2x rank
    lora_dropout: float = 0.0
    target_modules: str = "all-linear"

    # Optimisation — from OXE-AugE paper
    learning_rate: float = 5e-4
    weight_decay: float = 0.0
    batch_size: int = 8         # per-GPU; reduce if OOM
    grad_accum: int = 1
    num_steps: int = 25_000
    warmup_ratio: float = 0.04  # ~1k steps at 25k total
    grad_clip: float = 1.0
    save_every: int = 5_000

    # Data
    # datasets    : which LocalDatasetSpec entries to load (default: all ACTIVE)
    # target_robots: which of the 8 augmented robots to use (default: all)
    # pair_cache_dir: where to cache per-repo pair indices so rebuild is instant
    datasets: tuple = dataclasses.field(
        default_factory=lambda: tuple(ACTIVE_DATASETS)
    )
    target_robots: tuple = dataclasses.field(
        default_factory=lambda: tuple(AUGMENTED_ROBOTS.keys())
    )
    pair_cache_dir: str = "data/pair_cache"
    image_size: int = 224       # SigLIP / DINOv2 native resolution

    # Output
    output_dir: str = "checkpoints/cross_emb_openvla_oft"

    # Logging (Weights & Biases; main process only)
    use_wandb: bool = True
    wandb_project: str = "application-to-pi"
    wandb_run_name: Optional[str] = None
    wandb_log_every: int = 100

    # Hardware
    dtype: str = "bfloat16"
    use_flash_attn: bool = True


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _tensor_to_pil(img_t: torch.Tensor, size: int) -> "Image.Image":
    img_np = (img_t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(img_np).resize((size, size), Image.BILINEAR)


def _decode_task(row: dict) -> str:
    """Pull the task string from either the 'task' or 'natural_language_instruction' key."""
    for key in ("task", "natural_language_instruction", "language_instruction"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, (bytes, bytearray)):
            return val.decode("utf-8")
        if isinstance(val, str) and val:
            return val
    return "pick and place"


def _load_or_build_pairs(
    hf_dataset,
    cache_path: Path,
    max_episodes: Optional[int],
) -> List[int]:
    """Return pair indices, loading from JSON cache when available."""
    if cache_path.exists():
        with cache_path.open() as f:
            return json.load(f)

    # Build episode array once
    col = hf_dataset["episode_index"]
    ep_arr = (
        col.reshape(-1).numpy()
        if isinstance(col, torch.Tensor)
        else torch.stack(list(col)).reshape(-1).numpy()
    )
    all_pairs = np.flatnonzero(ep_arr[:-1] == ep_arr[1:]).tolist()

    if max_episodes is not None:
        keep = set(np.unique(ep_arr)[: max_episodes].tolist())
        all_pairs = [i for i in all_pairs if ep_arr[i] in keep]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as f:
        json.dump(all_pairs, f)
    return all_pairs


# ---------------------------------------------------------------------------
# RobotAugDataset  — one (local dataset × one target robot)
# ---------------------------------------------------------------------------
class RobotAugDataset(Dataset):
    """Yields (pil_image, instruction, action) for one target robot from a
    locally-stored OXE-AugE dataset.

    Each local dataset contains 8 augmented robot views per frame; this class
    exposes exactly one of them.  Create 8 instances (one per robot) to use
    all augmentations from a single source dataset.

    Action: 7-DoF Cartesian delta computed from consecutive ee_pose frames:
      [dx, dy, dz]  — translation delta (metres)
      [rx, ry, rz]  — imaginary part of canonical(q_next × q_cur⁻¹), w ≥ 0
      [gripper]     — joints[-1] normalised to [-1, 1]
    """

    def __init__(
        self,
        spec: LocalDatasetSpec,
        robot: str,
        image_size: int = 224,
        pair_cache_dir: Optional[Path] = None,
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.robot = robot
        self.image_size = image_size
        self._img_key    = f"observation.images.{robot}"
        self._ee_key     = f"observation.{robot}.ee_pose"   # (7,) xyz + quat xyzw
        self._joints_key = f"observation.{robot}.joints"    # (N,) joints; last = gripper
        self._robot_name = AUGMENTED_ROBOTS[robot]

        self.ds = LeRobotDataset(spec.repo_id, root=LOCAL_ROOT)

        slug = spec.repo_id.replace("/", "__")
        ep_tag = f"_ep{spec.max_episodes}" if spec.max_episodes else ""
        cache_file = (
            Path(pair_cache_dir) / f"{slug}{ep_tag}.json"
            if pair_cache_dir
            else Path(os.devnull)   # won't be written
        )
        self._pairs = _load_or_build_pairs(
            self.ds.hf_dataset, cache_file, spec.max_episodes
        )

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict:
        i = self._pairs[idx]
        cur = self.ds[i]
        nxt = self.ds[i + 1]

        pil   = _tensor_to_pil(cur[self._img_key], self.image_size)
        task  = _decode_task(cur)
        instr = f"In: What action should the {self._robot_name} robot take to {task}?\nOut:"

        ee_cur = cur[self._ee_key].float()
        ee_nxt = nxt[self._ee_key].float()
        delta_xyz = ee_nxt[:3] - ee_cur[:3]
        delta_rot = _quat_delta_imag_torch(ee_cur[3:], ee_nxt[3:])
        gripper   = (cur[self._joints_key].float()[-1:] * 2.0) - 1.0
        action    = torch.cat([delta_xyz, delta_rot, gripper])  # (7,)

        return {"pil_image": pil, "instruction": instr, "action": action}


# ---------------------------------------------------------------------------
def _quat_delta_imag_torch(q_cur: torch.Tensor, q_nxt: torch.Tensor) -> torch.Tensor:
    """Imaginary part of q_delta = q_nxt × q_cur⁻¹  (unit-quaternion, xyzw)."""
    from pose_kinematics import quat_delta_imag_np

    out = quat_delta_imag_np(
        q_cur.detach().float().cpu().numpy(),
        q_nxt.detach().float().cpu().numpy(),
    )
    return torch.as_tensor(out, dtype=q_cur.dtype, device=q_cur.device)


# ---------------------------------------------------------------------------
def build_combined_dataset(
    cfg: "TrainConfig",
) -> tuple[ConcatDataset, WeightedRandomSampler]:
    """Build (dataset, sampler) where the sampler gives equal weight to each
    source-robot FAMILY regardless of how many episodes it has on disk.

    Layout printed to stdout:
      [family/robot]  repo_name  :  N pairs
      ...
      total: T samples across F families × 8 robots
    """
    cache_dir = Path(cfg.pair_cache_dir) if cfg.pair_cache_dir else None

    # ── 1. build one RobotAugDataset per (spec × robot) ──────────────────────
    # Also track family membership so we can compute per-family weights.
    splits:        List[Dataset] = []
    family_labels: List[str]     = []   # parallel to splits

    for spec in cfg.datasets:
        for robot in cfg.target_robots:
            try:
                ds = RobotAugDataset(
                    spec, robot,
                    image_size=cfg.image_size,
                    pair_cache_dir=cache_dir,
                )
                splits.append(ds)
                family_labels.append(spec.family)
                print(
                    f"  [{spec.family:12s}/{robot:12s}]"
                    f"  {spec.repo_id.split('/')[-1]}: {len(ds):,} pairs"
                )
            except Exception as exc:
                print(f"  WARNING — skipping {spec.repo_id}/{robot}: {exc}")

    if not splits:
        raise RuntimeError("No datasets loaded. Check LOCAL_ROOT in datasets.py.")

    # ── 2. balanced weights — equal total weight per source family ────────────
    # weight_i = 1 / (count_of_samples_in_family_i)
    # This ensures E[samples from family A] == E[samples from family B].
    family_sizes: dict[str, int] = {}
    for ds, fam in zip(splits, family_labels):
        family_sizes[fam] = family_sizes.get(fam, 0) + len(ds)

    weights: List[float] = []
    for ds, fam in zip(splits, family_labels):
        w = 1.0 / family_sizes[fam]
        weights.extend([w] * len(ds))

    combined = ConcatDataset(splits)
    sampler  = WeightedRandomSampler(
        weights,
        num_samples=len(combined),
        replacement=True,
    )

    n_families = len(family_sizes)
    n_robots   = len(cfg.target_robots)
    print(
        f"\n  [data] {len(combined):,} total samples"
        f" | {n_families} families × {n_robots} robots"
        f" | {len(splits)} virtual datasets"
    )
    for fam, sz in sorted(family_sizes.items()):
        print(f"         family '{fam}': {sz:,} samples (w={1/sz:.2e})")

    return combined, sampler


def _collate_fn(batch: list) -> dict:
    return {
        "pil_images": [item["pil_image"] for item in batch],
        "instructions": [item["instruction"] for item in batch],
        "actions": torch.stack([item["action"] for item in batch]),  # (B, 7)
    }


def _dataloader_num_workers() -> int:
    """Cap workers to CPU affinity so PyTorch does not warn (e.g. Slurm cgroups)."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return min(4, max(0, n - 1))


def _flash_attn_importable() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


def _resolve_attn_implementation(cfg: TrainConfig) -> str:
    """Prefer FlashAttention2 when requested and installed; else PyTorch SDPA."""
    if not cfg.use_flash_attn:
        return "sdpa"
    if _flash_attn_importable():
        return "flash_attention_2"
    print(
        "[model] flash_attn is not installed — using SDPA. "
        "Install flash-attn on the GPU node or pass --no_flash_attn to silence."
    )
    return "sdpa"


# ---------------------------------------------------------------------------
# Model: OpenVLA-7b + LoRA on all linear layers
# ---------------------------------------------------------------------------
def build_model_and_processor(cfg: TrainConfig):
    """Load OpenVLA-7b and wrap all linear layers with LoRA (rank=32).

    LoRA targets (via "all-linear"):
      - SigLIP vision encoder: attention + MLP linear layers
      - DINOv2 vision encoder: attention + MLP linear layers
      - Vision-language projector: 2-layer MLP
      - LLaMA-2 backbone: q/k/v/o projections + gate/up/down MLP layers
    """
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForVision2Seq, AutoProcessor

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[cfg.dtype]
    attn_impl = _resolve_attn_implementation(cfg)

    print(f"[model] Loading {cfg.model_id} (dtype={cfg.dtype}, attn={attn_impl}) ...")
    processor = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        cfg.model_id,
        attn_implementation=attn_impl,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return processor, model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(cfg: TrainConfig) -> None:
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    # LoRA + vision-language models often skip subsets of parameters in a forward;
    # DDP requires find_unused_parameters=True when WORLD_SIZE>1.
    accelerator = Accelerator(
        mixed_precision="bf16" if cfg.dtype == "bfloat16" else "fp16",
        gradient_accumulation_steps=cfg.grad_accum,
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True),
        ],
    )
    is_main = accelerator.is_main_process

    if is_main:
        os.makedirs(cfg.output_dir, exist_ok=True)
        print(f"[train] output_dir={cfg.output_dir}  devices={accelerator.num_processes}")

    wb = None
    if is_main and cfg.use_wandb:
        import wandb

        cfg_dict = dataclasses.asdict(cfg)
        cfg_dict["datasets"]      = [s.repo_id for s in cfg.datasets]
        cfg_dict["target_robots"] = list(cfg.target_robots)
        wb = wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            config=cfg_dict,
        )

    # Data
    if is_main:
        print("[train] Building dataset ...")
    dataset, sampler = build_combined_dataset(cfg)
    nw = _dataloader_num_workers()
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,          # WeightedRandomSampler — no shuffle
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=_collate_fn,
        persistent_workers=nw > 0,
    )

    # Model + action head
    processor, model = build_model_and_processor(cfg)
    hidden_size = model.config.text_config.hidden_size
    action_head = ContinuousActionHead(hidden_size, ACTION_DIM)

    # Optimiser: AdamW over LoRA params + action head params
    trainable = (
        [p for p in model.parameters() if p.requires_grad]
        + list(action_head.parameters())
    )
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    # LR schedule: linear warm-up then constant
    warmup_steps = max(1, int(cfg.num_steps * cfg.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps
            ),
            torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0),
        ],
        milestones=[warmup_steps],
    )

    loss_fn = nn.MSELoss()

    model, action_head, optimizer, loader, scheduler = accelerator.prepare(
        model, action_head, optimizer, loader, scheduler
    )

    model.train()
    action_head.train()
    step = 0
    loader_iter = iter(loader)

    if is_main:
        print(f"[train] {cfg.num_steps:,} steps | batch={cfg.batch_size} | "
              f"grad_accum={cfg.grad_accum} | lr={cfg.learning_rate} | "
              f"LoRA rank={cfg.lora_rank} target={cfg.target_modules}")

    while step < cfg.num_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        with accelerator.accumulate(model):
            # Instructions already contain the full "In: … robot … Out:" prompt.
            inputs = processor(
                images=batch["pil_images"],
                text=batch["instructions"],
                return_tensors="pt",
                padding=True,
            ).to(accelerator.device)

            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1][:, -1, :]  # (B, hidden)

            action_pred = action_head(last_hidden)              # (B, 7)
            loss = loss_fn(action_pred, batch["actions"].float())

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(trainable, cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if is_main and step % 100 == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  step {step:>6}/{cfg.num_steps} | loss={loss.item():.4f} | lr={lr_now:.2e}")

        if wb is not None and step % cfg.wandb_log_every == 0:
            lr_now = scheduler.get_last_lr()[0]
            wandb.log(
                {
                    "train/loss": loss.item(),
                    "train/lr": lr_now,
                },
                step=step,
            )

        if is_main and step > 0 and step % cfg.save_every == 0:
            _save(cfg, accelerator, model, action_head, processor, tag=f"step_{step}")
            if wb is not None:
                wandb.log({"checkpoint/step": step}, step=step)

        step += 1

    if is_main:
        _save(cfg, accelerator, model, action_head, processor, tag="final")
        print(f"[train] Complete. Checkpoints in {cfg.output_dir}")

    if wb is not None:
        wandb.finish()


def _save(cfg, accelerator, model, action_head, processor, tag: str) -> None:
    out = os.path.join(cfg.output_dir, tag)
    os.makedirs(out, exist_ok=True)
    accelerator.unwrap_model(model).save_pretrained(out)
    processor.save_pretrained(out)
    torch.save(
        accelerator.unwrap_model(action_head).state_dict(),
        os.path.join(out, "action_head.pt"),
    )
    print(f"  [ckpt] {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="OpenVLA-OFT cross-embodiment fine-tuning via OXE-AugE"
    )
    parser.add_argument("--model_id", default="openvla/openvla-7b")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--num_steps", type=int, default=25_000)
    parser.add_argument("--save_every", type=int, default=5_000)
    parser.add_argument("--output_dir", default="checkpoints/cross_emb_openvla_oft")
    parser.add_argument("--pair_cache_dir", default="data/pair_cache",
                        help="Directory for cached pair indices (speeds up restarts)")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--no_flash_attn", action="store_true")
    parser.add_argument("--robots", nargs="+", default=None, metavar="ROBOT",
                        help=f"Subset of target robots (default: all 8). "
                             f"Choices: {list(AUGMENTED_ROBOTS)}")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_project", default="application-to-pi")
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--wandb_log_every", type=int, default=100)
    args = parser.parse_args()

    cfg = TrainConfig(
        model_id=args.model_id,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_steps=args.num_steps,
        save_every=args.save_every,
        output_dir=args.output_dir,
        pair_cache_dir=args.pair_cache_dir,
        dtype=args.dtype,
        use_flash_attn=not args.no_flash_attn,
        target_robots=tuple(args.robots) if args.robots else tuple(AUGMENTED_ROBOTS.keys()),
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_log_every=args.wandb_log_every,
    )
    train(cfg)
