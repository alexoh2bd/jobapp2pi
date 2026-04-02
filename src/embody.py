"""
OpenVLA-OFT fine-tuning on Kinova Gen3 + Robotiq 2f-85 via OXE-AugE.

Pipeline
--------
1. Load all 16 OXE-AugE Kinova3-augmented datasets from HuggingFace (LeRobot format).
2. Mix in original source robot data for embodiment diversity.
3. Fine-tune OpenVLA-OFT with LoRA (rank=32, all-linear, lr=5e-4, 25k steps).

Action space: 7-DoF Cartesian delta [dx, dy, dz, drx, dry, drz, gripper]
  - xyz:     delta end-effector position (metres)
  - rot:     imaginary part of q_delta = q_next x q_cur^-1  (~axis-angle / 2)
  - gripper: normalised gripper width in [-1, 1]

Usage (single GPU):
    python embody.py

Usage (multi-GPU via torchrun / accelerate):
    torchrun --nproc_per_node=8 embody.py --batch_size 2 --grad_accum 4

Requirements (add to pyproject.toml if missing):
    peft>=0.11.0
    accelerate>=0.30.0
    wandb>=0.25.0   # optional; use --no_wandb to disable
"""

from __future__ import annotations

import dataclasses
import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

# ---------------------------------------------------------------------------
# OXE-AugE: 16 source datasets augmented to Kinova Gen3 + Robotiq 2f-85
#
# TODO: all names below marked 404 were wrong. Visit huggingface.co/oxe-auge,
# find the exact repo names, and uncomment / replace them.
#
# Confirmed names (from dataloader.ipynb + first run logs):
#   "oxe-auge/nyu_franka_play_dataset_val_augmented"  — notebook confirmed
#   "oxe-auge/austin_buds_dataset_augmented"           — was actively fetching 507 files
#
# Naming pattern observed: some repos include a split infix (_val_, _train_)
# and drop the _converted_externally_to_rlds suffix from the OXE TFDS name.
# ---------------------------------------------------------------------------
OXE_AUGE_KINOVA3_REPOS: List[str] = [
    "oxe-auge/nyu_franka_play_dataset_val_augmented",   # confirmed
    "oxe-auge/austin_buds_dataset_augmented",           # confirmed (repo exists)
    # --- 404 on first run; replace with correct names from huggingface.co/oxe-auge ---
    # "oxe-auge/fractal20220817_data_augmented",
    # "oxe-auge/kuka_augmented",
    # "oxe-auge/bridge_augmented",
    # "oxe-auge/taco_play_augmented",
    # "oxe-auge/jaco_play_augmented",
    # "oxe-auge/berkeley_cable_routing_augmented",
    # "oxe-auge/roboturk_augmented",
    # "oxe-auge/nyu_door_opening_surprising_effectiveness_augmented",
    # "oxe-auge/viola_augmented",
    # "oxe-auge/berkeley_autolab_ur5_augmented",
    # "oxe-auge/toto_augmented",
    # "oxe-auge/language_table_augmented",
    # "oxe-auge/columbia_cairlab_pusht_real_augmented",
    # "oxe-auge/stanford_hydra_dataset_augmented",
]

# Key note from notebook: robot name in OXE-AugE HF datasets is "kinova3",
# but the raw OXE envlogger uses "kinova_gen3". We use "kinova3" here.
ROBOT = "kinova3"
IMAGE_KEY = f"observation.images.{ROBOT}"
EE_POSE_KEY = f"observation.{ROBOT}.ee_pose"   # (7,): xyz + quaternion xyzw
JOINTS_KEY = f"observation.{ROBOT}.joints"     # (8,): 7 joints + gripper width
ACTION_DIM = 7  # [dx, dy, dz, drx, dry, drz, gripper]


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
    repos: tuple = dataclasses.field(default_factory=lambda: tuple(OXE_AUGE_KINOVA3_REPOS))
    image_size: int = 224       # SigLIP / DINOv2 native resolution

    # Output
    output_dir: str = "checkpoints/kinova3_openvla_oft"

    # Logging (Weights & Biases; main process only)
    use_wandb: bool = True
    wandb_project: str = "application-to-pi"
    wandb_run_name: Optional[str] = None
    wandb_log_every: int = 100  # align with console; set 1 to log every step

    # Hardware
    dtype: str = "bfloat16"
    use_flash_attn: bool = True


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class Kinova3OXEDataset(Dataset):
    """Single OXE-AugE dataset yielding (pil_image, instruction, action) triples.

    Actions are Cartesian deltas computed from consecutive ee_pose frames:
      - translation:  ee_pose[t+1, :3] - ee_pose[t, :3]
      - rotation:     imaginary part of q_next x q_cur^-1  (3-vector)
      - gripper:      joints[t, -1] normalised to [-1, 1]

    Only consecutive frames within the same episode are used.
    """

    def __init__(self, repo_id: str, image_size: int = 224) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.ds = LeRobotDataset(repo_id)
        self.image_size = image_size
        self._pairs = self._build_pairs()

    def _build_pairs(self) -> List[int]:
        """Return indices i where frame i and i+1 are in the same episode.

        Uses the `episode_index` column in one pass. Do **not** loop with
        `self.ds[i]` — that triggers full row loads (images/video) per index and
        can take hours on large datasets.
        """
        hf = self.ds.hf_dataset
        col = hf["episode_index"]
        if isinstance(col, torch.Tensor):
            ep = col.reshape(-1).numpy()
        else:
            ep = torch.stack(list(col)).reshape(-1).numpy()
        same_ep = ep[:-1] == ep[1:]
        return np.flatnonzero(same_ep).tolist()

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, idx: int) -> dict:
        i = self._pairs[idx]
        cur = self.ds[i]
        nxt = self.ds[i + 1]

        # Image: (C, H, W) float in [0,1] -> PIL
        img_t = cur[IMAGE_KEY]
        img_np = (img_t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        pil = Image.fromarray(img_np).resize((self.image_size, self.image_size), Image.BILINEAR)

        # Instruction
        instr = cur.get("language_instruction", b"pick and place")
        if isinstance(instr, (bytes, bytearray)):
            instr = instr.decode("utf-8")
        elif not isinstance(instr, str):
            instr = "pick and place"

        # Action: 7-DoF Cartesian delta
        ee_cur = cur[EE_POSE_KEY].float()   # (7,) xyz + quat xyzw
        ee_nxt = nxt[EE_POSE_KEY].float()

        delta_xyz = ee_nxt[:3] - ee_cur[:3]                         # (3,)
        delta_rot = _quat_delta_imag(ee_cur[3:], ee_nxt[3:])        # (3,)
        gripper = (cur[JOINTS_KEY].float()[-1:] * 2.0) - 1.0        # (1,)

        action = torch.cat([delta_xyz, delta_rot, gripper], dim=0)  # (7,)

        return {"pil_image": pil, "instruction": instr, "action": action}


def _quat_delta_imag(q_cur: torch.Tensor, q_nxt: torch.Tensor) -> torch.Tensor:
    """Imaginary part of q_delta = q_nxt x q_cur^-1  (unit-quaternion, xyzw convention).

    For small rotations this approximates axis * sin(theta/2) ~ half the axis-angle.
    """
    q_c = q_cur / (q_cur.norm() + 1e-8)
    q_n = q_nxt / (q_nxt.norm() + 1e-8)

    # q_cur^-1 = conjugate: negate xyz, keep w
    cx, cy, cz, cw = -q_c[0], -q_c[1], -q_c[2], q_c[3]
    nx, ny, nz, nw = q_n[0], q_n[1], q_n[2], q_n[3]

    # Hamilton product q_n x q_c_inv
    rx = nw * cx + nx * cw + ny * cz - nz * cy
    ry = nw * cy - nx * cz + ny * cw + nz * cx
    rz = nw * cz + nx * cy - ny * cx + nz * cw

    return torch.stack([rx, ry, rz])


def build_combined_dataset(cfg: TrainConfig) -> Dataset:
    splits: List[Dataset] = []
    for repo_id in cfg.repos:
        try:
            ds = Kinova3OXEDataset(repo_id, image_size=cfg.image_size)
            splits.append(ds)
            print(f"  [data] {repo_id}: {len(ds):,} pairs")
        except Exception as exc:
            print(f"  [data] WARNING — skipping {repo_id}: {exc}")
    if not splits:
        raise RuntimeError("No datasets loaded. Verify repo IDs at huggingface.co/oxe-auge.")
    combined = ConcatDataset(splits)
    print(f"  [data] total: {len(combined):,} pairs")
    return combined


def _collate_fn(batch: list) -> dict:
    return {
        "pil_images": [item["pil_image"] for item in batch],
        "instructions": [item["instruction"] for item in batch],
        "actions": torch.stack([item["action"] for item in batch]),  # (B, 7)
    }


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
    attn_impl = "flash_attention_2" if cfg.use_flash_attn else "sdpa"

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
# OFT action head: continuous regression replacing discrete token prediction
# ---------------------------------------------------------------------------
class ContinuousActionHead(nn.Module):
    """2-layer MLP: LLM last-token hidden state -> 7-DoF Cartesian action.

    This is the core of the OFT recipe — replaces next-token action prediction
    with direct continuous regression, enabling 25-50x faster inference.
    """

    def __init__(self, hidden_size: int, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, action_dim),
        )

    def forward(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(last_hidden.float())


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(cfg: TrainConfig) -> None:
    from accelerate import Accelerator

    accelerator = Accelerator(
        mixed_precision="bf16" if cfg.dtype == "bfloat16" else "fp16",
        gradient_accumulation_steps=cfg.grad_accum,
    )
    is_main = accelerator.is_main_process

    if is_main:
        os.makedirs(cfg.output_dir, exist_ok=True)
        print(f"[train] output_dir={cfg.output_dir}  devices={accelerator.num_processes}")

    wb = None
    if is_main and cfg.use_wandb:
        import wandb

        cfg_dict = dataclasses.asdict(cfg)
        cfg_dict["repos"] = list(cfg.repos)
        wb = wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            config=cfg_dict,
        )

    # Data
    if is_main:
        print("[train] Building dataset ...")
    dataset = build_combined_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=True,
        drop_last=True,
        collate_fn=_collate_fn,
        persistent_workers=True,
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
            prompts = [
                f"In: What action should the robot take to {instr}?\nOut:"
                for instr in batch["instructions"]
            ]
            inputs = processor(
                images=batch["pil_images"],
                text=prompts,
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
        description="OpenVLA-OFT fine-tuning on Kinova3 via OXE-AugE"
    )
    parser.add_argument("--model_id", default="openvla/openvla-7b")
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--num_steps", type=int, default=25_000)
    parser.add_argument("--save_every", type=int, default=5_000)
    parser.add_argument("--output_dir", default="data/cpt_kinova3_openvla_oft")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--no_flash_attn", action="store_true")
    parser.add_argument(
        "--repos", nargs="+", default=None, metavar="HF_REPO_ID",
        help="Override dataset list (default: all 16 OXE-AugE Kinova3 repos)",
    )
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")
    parser.add_argument("--wandb_project", default="application-to-pi")
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument(
        "--wandb_log_every",
        type=int,
        default=100,
        help="Log train/loss and train/lr to W&B every N steps",
    )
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
        dtype=args.dtype,
        use_flash_attn=not args.no_flash_attn,
        repos=tuple(args.repos) if args.repos else tuple(OXE_AUGE_KINOVA3_REPOS),
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_log_every=args.wandb_log_every,
    )
    train(cfg)
