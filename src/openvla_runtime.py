"""Load OpenVLA-OFT checkpoint and run 7-DoF action inference."""

from __future__ import annotations

import os
import time
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from openvla_shared import ACTION_DIM, ContinuousActionHead


def _resolve_attn_implementation(use_flash_attn: bool) -> str:
    if not use_flash_attn:
        return "sdpa"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return "sdpa"
    return "flash_attention_2"


def load_openvla_oft(
    checkpoint_dir: str,
    model_id: Optional[str] = None,
    dtype: str = "bfloat16",
    device: Optional[Union[str, torch.device]] = None,
    use_flash_attn: bool = False,
) -> tuple[object, nn.Module, ContinuousActionHead]:
    """
    Load processor, PEFT-wrapped vision-language model, and trained action head.

    ``checkpoint_dir`` must contain HuggingFace PEFT save (adapter), processor files,
    and ``action_head.pt`` from training.
    """
    from peft import PeftModel
    from transformers import AutoModelForVision2Seq, AutoProcessor

    checkpoint_dir = os.path.abspath(checkpoint_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, str):
        device = torch.device(device)

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype]
    attn_impl = _resolve_attn_implementation(use_flash_attn)

    if model_id is None:
        import json

        adapter_cfg = os.path.join(checkpoint_dir, "adapter_config.json")
        if os.path.isfile(adapter_cfg):
            with open(adapter_cfg) as f:
                model_id = json.load(f).get(
                    "base_model_name_or_path", "openvla/openvla-7b"
                )
        else:
            model_id = "openvla/openvla-7b"

    processor = AutoProcessor.from_pretrained(
        checkpoint_dir, trust_remote_code=True
    )
    base = AutoModelForVision2Seq.from_pretrained(
        model_id,
        attn_implementation=attn_impl,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, checkpoint_dir)
    model.eval()

    hidden_size = model.config.text_config.hidden_size
    action_head = ContinuousActionHead(hidden_size, ACTION_DIM)
    head_path = os.path.join(checkpoint_dir, "action_head.pt")
    if not os.path.isfile(head_path):
        raise FileNotFoundError(f"Missing action head: {head_path}")
    action_head.load_state_dict(torch.load(head_path, map_location="cpu"))
    action_head.eval()

    model.to(device)
    action_head.to(device)

    return processor, model, action_head


@torch.inference_mode()
def predict_action_delta(
    processor: object,
    model: nn.Module,
    action_head: ContinuousActionHead,
    pil_image: Image.Image,
    instruction: str,
    device: torch.device,
) -> np.ndarray:
    """Single forward pass → (7,) float32 delta action."""
    inputs = processor(
        images=pil_image,
        text=instruction,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    outputs = model(**inputs, output_hidden_states=True)
    last_hidden = outputs.hidden_states[-1][:, -1, :]
    action = action_head(last_hidden)
    return action.squeeze(0).float().cpu().numpy()


def run_inference_loop(
    processor: object,
    model: nn.Module,
    action_head: ContinuousActionHead,
    pil_image: Image.Image,
    instruction: str,
    device: torch.device,
    rate_hz: float,
    num_steps: int,
    log: bool = True,
    recorder: Optional[object] = None,
) -> None:
    """Dry-run: print actions at fixed rate (no robot). Optional episode recording."""
    dt = 1.0 / rate_hz
    rec = recorder
    try:
        for i in range(num_steps):
            t0 = time.perf_counter()
            delta = predict_action_delta(
                processor, model, action_head, pil_image, instruction, device
            )
            if log:
                print(f"step {i} delta={np.array2string(delta, precision=4)}")
            if rec is not None:
                rec.append_step(pil_image, delta)
            elapsed = time.perf_counter() - t0
            sleep = max(0.0, dt - elapsed)
            if sleep > 0:
                time.sleep(sleep)
    finally:
        if rec is not None:
            out = rec.finalize()
            print(f"[record] episode saved to {out}", flush=True)


if __name__ == "__main__":
    import argparse

    from inference_recording import InferenceEpisodeRecorder, next_episode_index

    _p = argparse.ArgumentParser(description="OpenVLA-OFT inference at fixed rate (no robot)")
    _p.add_argument("--checkpoint_dir", type=str, required=True)
    _p.add_argument("--image", type=str, required=True)
    _p.add_argument("--instruction", type=str, required=True)
    _p.add_argument(
        "--robot_name",
        type=str,
        default="Kinova Gen3",
    )
    _p.add_argument("--rate_hz", type=float, default=8.0)
    _p.add_argument("--num_steps", type=int, default=5)
    _p.add_argument("--model_id", type=str, default=None)
    _p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    _p.add_argument("--no_flash_attn", action="store_true")
    _p.add_argument("--record_dir", type=str, default=None)
    _p.add_argument("--record_episode", type=int, default=None)
    _args = _p.parse_args()

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _proc, _model, _head = load_openvla_oft(
        _args.checkpoint_dir,
        model_id=_args.model_id,
        dtype=_args.dtype,
        device=_device,
        use_flash_attn=not _args.no_flash_attn,
    )
    _pil = Image.open(_args.image).convert("RGB")
    _prompt = (
        f"In: What action should the {_args.robot_name} robot take to {_args.instruction}?\nOut:"
    )
    _rec = None
    if _args.record_dir:
        _ep = (
            _args.record_episode
            if _args.record_episode is not None
            else next_episode_index(_args.record_dir)
        )
        _rec = InferenceEpisodeRecorder(
            _args.record_dir,
            episode_index=_ep,
            instruction=_args.instruction,
            prompt=_prompt,
            rate_hz=float(_args.rate_hz),
            checkpoint_dir=os.path.abspath(_args.checkpoint_dir),
        )
    run_inference_loop(
        _proc,
        _model,
        _head,
        _pil,
        _prompt,
        _device,
        _args.rate_hz,
        _args.num_steps,
        log=True,
        recorder=_rec,
    )
