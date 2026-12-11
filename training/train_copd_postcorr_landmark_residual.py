#!/usr/bin/env python3
"""Train a landmark-supervised residual after the strong direct CorrField field."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from residual_svf_utils import (
    build_model,
    compose,
    exp_velocity,
    global_ncc_loss,
    gradient_loss,
    jacobian_determinant,
    load_field,
    model_input,
    sample_points,
    warp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--direct-pred-dir", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--nifti-root", required=True, type=Path)
    parser.add_argument("--feature-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", type=int, default=tuple(range(1, 9)))
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-velocity", type=float, default=2.0)
    parser.add_argument("--ss-steps", type=int, default=6)
    parser.add_argument("--ncc-weight", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.05)
    parser.add_argument("--jac-weight", type=float, default=10.0)
    parser.add_argument("--jac-min", type=float, default=0.05)
    parser.add_argument("--velocity-weight", type=float, default=0.10)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def zero_output(model: torch.nn.Module) -> None:
    found = 0
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
            if module.out_channels == 3:
                torch.nn.init.zeros_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
                found += 1
    if found == 0:
        raise RuntimeError("No three-channel output layer found")


def load_case(args: argparse.Namespace, case: int) -> dict[str, torch.Tensor | str]:
    subject = f"9{case:03d}"
    with np.load(args.cache_dir / "cases" / f"NLST_{subject}.npz") as archive:
        output: dict[str, torch.Tensor | str] = {
            key: torch.from_numpy(archive[key].astype(np.float32))[None]
            for key in ("fixed", "moving", "fixed_mask", "moving_mask")
        }
    fixed_image = nib.load(str(args.nifti_root / f"COPD_{case:04d}_INSP.nii.gz"))
    moving_image = nib.load(str(args.nifti_root / f"COPD_{case:04d}_EXP.nii.gz"))
    if fixed_image.shape != moving_image.shape:
        raise ValueError(f"COPD{case} phase shape mismatch")
    native_shape = np.asarray(fixed_image.shape, dtype=np.float32)
    low_shape = np.asarray(output["fixed"].shape[-3:], dtype=np.float32)
    scale_to_low = (low_shape - 1.0) / (native_shape - 1.0)
    low_spacing = (
        np.asarray(fixed_image.header.get_zooms()[:3], dtype=np.float32)
        * (native_shape - 1.0)
        / (low_shape - 1.0)
    )
    initial_full = torch.from_numpy(
        load_field(args.direct_pred_dir / f"NLST_{subject}_DVF.nii.gz")
    )[None]
    initial_low = F.interpolate(
        initial_full, size=tuple(int(v) for v in low_shape), mode="trilinear", align_corners=True
    )
    initial_low = initial_low * torch.from_numpy(scale_to_low).view(1, 3, 1, 1, 1)
    output["initial"] = initial_low

    raw_case = args.raw_root / f"copd{case}"
    fixed_native = (
        np.loadtxt(raw_case / f"copd{case}_300_iBH_xyz_r1.txt").astype(np.float32)
        - 1.0
    )
    moving_native = (
        np.loadtxt(raw_case / f"copd{case}_300_eBH_xyz_r1.txt").astype(np.float32)
        - 1.0
    )
    output["fixed_points"] = torch.from_numpy(fixed_native * scale_to_low[None])
    output["moving_points"] = torch.from_numpy(moving_native * scale_to_low[None])
    output["low_spacing"] = torch.from_numpy(low_spacing)
    output["subject"] = subject
    return output


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
    channels: tuple[int, ...],
) -> None:
    config = {
        **vars(args),
        "cache_dir": str(args.cache_dir),
        "direct_pred_dir": str(args.direct_pred_dir),
        "raw_root": str(args.raw_root),
        "nifti_root": str(args.nifti_root),
        "feature_checkpoint": str(args.feature_checkpoint),
        "output_dir": str(args.output_dir),
        "channels": channels,
    }
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": step,
            "config": config,
            "train_cases": list(args.cases),
            "stage": "post_direct_corrfield",
        },
        str(path),
    )


def main() -> None:
    args = parse_args()
    if any(case > 8 for case in args.cases):
        raise ValueError("COPD9/10 are holdout-only")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)

    feature_payload = torch.load(
        args.feature_checkpoint, map_location=device, weights_only=False
    )
    channels = tuple(int(value) for value in feature_payload["config"]["channels"])
    model = build_model(channels).to(device)
    model.load_state_dict(feature_payload["state_dict"])
    zero_output(model)
    model.train()

    output = args.output_dir
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "cache_dir": str(args.cache_dir),
        "direct_pred_dir": str(args.direct_pred_dir),
        "raw_root": str(args.raw_root),
        "nifti_root": str(args.nifti_root),
        "feature_checkpoint": str(args.feature_checkpoint),
        "output_dir": str(args.output_dir),
        "channels": channels,
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    cases = {case: load_case(args, case) for case in args.cases}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_steps, eta_min=args.lr * 0.1
    )
    generator = random.Random(args.seed)
    log = (output / "train.jsonl").open("w")
    started = time.time()

    for step in range(1, args.max_steps + 1):
        case = generator.choice(list(args.cases))
        batch = cases[case]
        fixed = batch["fixed"].to(device)
        moving = batch["moving"].to(device)
        fixed_mask = batch["fixed_mask"].to(device)
        moving_mask = batch["moving_mask"].to(device)
        initial = batch["initial"].to(device)
        velocity = args.max_velocity * torch.tanh(
            model(model_input(fixed, moving, fixed_mask, moving_mask, initial))
        )
        residual = exp_velocity(velocity, args.ss_steps)
        total = compose(initial, residual)
        fixed_points = batch["fixed_points"].to(device)
        moving_points = batch["moving_points"].to(device)
        spacing = batch["low_spacing"].to(device)
        predicted = fixed_points + sample_points(total, fixed_points)
        point_errors = torch.sqrt(
            (((predicted - moving_points) * spacing).square()).sum(1) + 1e-4
        )
        landmark = point_errors.mean()
        warped = warp(moving, total, padding="border")
        ncc = global_ncc_loss(fixed, warped, fixed_mask)
        smooth = gradient_loss(velocity)
        jacobian = jacobian_determinant(total)
        jac = F.relu(args.jac_min - jacobian).square().mean()
        velocity_penalty = velocity.square().mean()
        loss = (
            landmark
            + args.ncc_weight * ncc
            + args.smooth_weight * smooth
            + args.jac_weight * jac
            + args.velocity_weight * velocity_penalty
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        row = {
            "global_step": step,
            "case": case,
            "loss": float(loss.detach()),
            "landmark_tre_mm": float(landmark.detach()),
            "ncc": float(ncc.detach()),
            "smooth": float(smooth.detach()),
            "jac": float(jac.detach()),
            "fold_fraction": float((jacobian <= 0).float().mean().detach()),
            "velocity_rms": float(torch.sqrt(velocity_penalty.detach())),
            "grad_norm": float(grad_norm),
            "lr": float(schedule.get_last_lr()[0]),
            "elapsed_seconds": time.time() - started,
        }
        log.write(json.dumps(row, sort_keys=True) + "\n")
        log.flush()
        if step == 1 or step % 5 == 0:
            print(json.dumps(row, sort_keys=True), flush=True)
        if step % args.checkpoint_every == 0:
            save_checkpoint(
                checkpoints / f"step_{step:06d}.trch",
                model,
                optimizer,
                step,
                args,
                channels,
            )
    save_checkpoint(output / "final.trch", model, optimizer, args.max_steps, args, channels)
    log.close()


if __name__ == "__main__":
    main()
