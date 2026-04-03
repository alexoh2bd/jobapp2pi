#!/usr/bin/env python3
"""
Kinova Gen3 + OpenVLA-OFT bridge: camera/image → policy → predicted pose → Kortex twist.

Uses internal ``pose_pred`` integration (not measured FK each step) to match training;
optional periodic resync of ``pose_pred`` from ``GetMeasuredCartesianPose``.

Dry-run (no robot, no kortex_api):
  PYTHONPATH=src python src/run_kinova_openvla.py --checkpoint_dir ... --image x.png --dry_run

Robot:
  PYTHONPATH=src python src/run_kinova_openvla.py --checkpoint_dir ... --image x.png --robot_ip 192.168.1.10

Record image + action (+ predicted pose) episodes (LeRobot-friendly folders):
  PYTHONPATH=src python src/run_kinova_openvla.py ... --record_dir ./data/inference_episodes --max_steps 500
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
from PIL import Image

if __name__ == "__main__":
    _src = os.path.dirname(os.path.abspath(__file__))
    if _src not in sys.path:
        sys.path.insert(0, _src)

from inference_recording import InferenceEpisodeRecorder, next_episode_index
from kortex_client import (
    KortexConnectionConfig,
    default_reference_frame_base,
    kortex_tcp_session,
)
from openvla_runtime import load_openvla_oft, predict_action_delta
from pose_kinematics import clamp_twist, delta_to_twist, integrate_ee_pose


def _load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _capture_frame(camera_index: int) -> Image.Image:
    import cv2

    cap = cv2.VideoCapture(camera_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read camera {camera_index}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame)


def _run_loop(
    *,
    processor,
    model,
    action_head,
    device: torch.device,
    prompt: str,
    get_pil,
    rate_hz: float,
    max_steps: int,
    dry_run: bool,
    robot_ip: str,
    robot_user: str,
    robot_password: str,
    v_max: float,
    omega_max: float,
    resync_every: int,
    recorder: Optional[InferenceEpisodeRecorder] = None,
) -> None:
    dt = 1.0 / rate_hz
    ref_frame = None

    def body(kortex_opt: Optional[object]) -> None:
        nonlocal ref_frame
        pose_pred: np.ndarray
        if kortex_opt is not None:
            ref_frame = default_reference_frame_base()
            kortex_opt.select_operating_mode_jog_manual()
            pose_pred = kortex_opt.measured_pose_to_ee7()
        else:
            pose_pred = np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float64)

        step = 0
        while step < max_steps:
            t_loop = time.perf_counter()
            pil = get_pil()

            delta = predict_action_delta(
                processor, model, action_head, pil, prompt, device
            )
            v, omega = delta_to_twist(delta, dt)
            v, omega = clamp_twist(v, omega, v_max, omega_max)

            pose_pred = integrate_ee_pose(pose_pred, delta)

            if kortex_opt is not None:
                if resync_every > 0 and step > 0 and step % resync_every == 0:
                    pose_pred = kortex_opt.measured_pose_to_ee7()
                kortex_opt.send_twist(
                    v, omega, reference_frame=ref_frame, duration_seconds=0.0
                )
                kortex_opt.send_gripper_normalized(float(delta[6]))
            else:
                print(
                    f"step {step} delta[:6]={np.round(delta[:6], 4)} g={delta[6]:.4f} "
                    f"pose[:3]={np.round(pose_pred[:3], 4)}"
                )

            if recorder is not None:
                recorder.append_step(
                    pil,
                    delta,
                    predicted_ee_pose=pose_pred,
                )

            step += 1
            elapsed = time.perf_counter() - t_loop
            sleep_t = max(0.0, dt - elapsed)
            if sleep_t > 0:
                time.sleep(sleep_t)

    try:
        if dry_run:
            body(None)
        else:
            cfg = KortexConnectionConfig(
                ip=robot_ip,
                username=robot_user,
                password=robot_password,
            )
            with kortex_tcp_session(cfg) as kortex:
                try:
                    body(kortex)
                finally:
                    try:
                        kortex.stop()
                    except Exception:
                        pass
    finally:
        if recorder is not None:
            out = recorder.finalize()
            print(f"[record] episode saved to {out}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description="OpenVLA-OFT → Kinova Kortex bridge")
    p.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Fine-tuned checkpoint (adapter + processor + action_head.pt)",
    )
    p.add_argument("--model_id", type=str, default=None)
    p.add_argument("--instruction", type=str, required=True)
    p.add_argument(
        "--robot_name",
        type=str,
        default="Kinova Gen3",
    )
    p.add_argument("--image", type=str, default=None)
    p.add_argument("--camera", type=int, default=None)
    p.add_argument("--rate_hz", type=float, default=8.0)
    p.add_argument("--max_steps", type=int, default=10_000)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--robot_ip", type=str, default="192.168.1.10")
    p.add_argument("--robot_user", type=str, default="admin")
    p.add_argument("--robot_password", type=str, default="admin")
    p.add_argument("--v_max", type=float, default=0.5)
    p.add_argument("--omega_max", type=float, default=1.0)
    p.add_argument("--resync_every", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--no_flash_attn", action="store_true")
    p.add_argument(
        "--record_dir",
        type=str,
        default=None,
        help="If set, save each step's camera image and 7-DoF action under episode_*/ (LeRobot-friendly layout)",
    )
    p.add_argument(
        "--record_episode",
        type=int,
        default=None,
        help="Episode index for folder name (default: next free under record_dir)",
    )
    args = p.parse_args()

    if args.image is None and args.camera is None:
        p.error("Provide --image and/or --camera")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model, action_head = load_openvla_oft(
        args.checkpoint_dir,
        model_id=args.model_id,
        dtype=args.dtype,
        device=device,
        use_flash_attn=not args.no_flash_attn,
    )

    prompt = (
        f"In: What action should the {args.robot_name} robot take to {args.instruction}?\nOut:"
    )

    pil_cache: list[Optional[Image.Image]] = [None]

    recorder: Optional[InferenceEpisodeRecorder] = None
    if args.record_dir:
        ep_idx = (
            args.record_episode
            if args.record_episode is not None
            else next_episode_index(args.record_dir)
        )
        recorder = InferenceEpisodeRecorder(
            args.record_dir,
            episode_index=ep_idx,
            instruction=args.instruction,
            prompt=prompt,
            rate_hz=float(args.rate_hz),
            checkpoint_dir=os.path.abspath(args.checkpoint_dir),
            extra={"dry_run": args.dry_run, "robot_ip": args.robot_ip},
        )

    def get_pil() -> Image.Image:
        if args.camera is not None:
            return _capture_frame(args.camera)
        if pil_cache[0] is None:
            pil_cache[0] = _load_image(args.image)  # type: ignore[arg-type]
        return pil_cache[0]  # type: ignore[return-value]

    _run_loop(
        processor=processor,
        model=model,
        action_head=action_head,
        device=device,
        prompt=prompt,
        get_pil=get_pil,
        rate_hz=float(args.rate_hz),
        max_steps=int(args.max_steps),
        dry_run=bool(args.dry_run),
        robot_ip=args.robot_ip,
        robot_user=args.robot_user,
        robot_password=args.robot_password,
        v_max=float(args.v_max),
        omega_max=float(args.omega_max),
        resync_every=int(args.resync_every),
        recorder=recorder,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
