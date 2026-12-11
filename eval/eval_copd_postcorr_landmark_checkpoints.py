#!/usr/bin/env python3
"""In-memory COPD9/10 evaluation for post-CorrField residual checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from residual_svf_utils import (
    array_to_low_tensor,
    build_model,
    compose,
    estimate_lung_mask,
    exp_velocity,
    load_field,
    load_native_ct,
    model_input,
    normalize_ct,
    resize_tensor,
    sample_points,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-root", required=True, type=Path)
    parser.add_argument("--direct-pred-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--nifti-root", required=True, type=Path)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=(0.25, 0.5, 0.75, 1.0))
    parser.add_argument("--cases", nargs="+", type=int, default=(9, 10))
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    cached = {}
    for case in args.cases:
        subject = f"9{case:03d}"
        fixed, _ = load_native_ct(
            args.val_root / "ct_data" / f"NLST_{subject}_INSP.nii.gz"
        )
        moving, _ = load_native_ct(
            args.val_root / "ct_data" / f"NLST_{subject}_EXP.nii.gz"
        )
        full_shape = tuple(int(v) for v in fixed.shape)
        low_shape = tuple(v // 2 for v in full_shape)
        fixed_low = array_to_low_tensor(normalize_ct(fixed), low_shape)[None].to(device)
        moving_low = array_to_low_tensor(normalize_ct(moving), low_shape)[None].to(device)
        fixed_mask = array_to_low_tensor(
            estimate_lung_mask(fixed).astype(np.float32), low_shape, mode="nearest"
        )[None].to(device)
        moving_mask = array_to_low_tensor(
            estimate_lung_mask(moving).astype(np.float32), low_shape, mode="nearest"
        )[None].to(device)
        initial_full = torch.from_numpy(
            load_field(args.direct_pred_dir / f"NLST_{subject}_DVF.nii.gz")
        )[None].to(device)
        initial_low = resize_tensor(initial_full, low_shape) / 2.0
        network_shape = tuple(((v + 15) // 16) * 16 for v in low_shape)
        px, py, pz = (network_shape[i] - low_shape[i] for i in range(3))
        padding = (0, pz, 0, py, 0, px)
        network_input = model_input(
            F.pad(fixed_low, padding, mode="replicate"),
            F.pad(moving_low, padding, mode="replicate"),
            F.pad(fixed_mask, padding),
            F.pad(moving_mask, padding),
            F.pad(initial_low, padding, mode="replicate"),
        )
        raw_case = args.raw_root / f"copd{case}"
        fixed_points = torch.from_numpy(
            np.loadtxt(raw_case / f"copd{case}_300_iBH_xyz_r1.txt").astype(np.float32)
            - 1.0
        ).to(device)
        moving_points = torch.from_numpy(
            np.loadtxt(raw_case / f"copd{case}_300_eBH_xyz_r1.txt").astype(np.float32)
            - 1.0
        ).to(device)
        spacing = torch.tensor(
            nib.load(str(args.nifti_root / f"COPD_{case:04d}_INSP.nii.gz"))
            .header.get_zooms()[:3],
            device=device,
        )
        cached[case] = {
            "network_input": network_input,
            "low_shape": low_shape,
            "full_shape": full_shape,
            "initial_full": initial_full,
            "fixed_points": fixed_points,
            "moving_points": moving_points,
            "spacing": spacing,
        }

    rows = []
    for step in args.steps:
        path = args.checkpoint_dir / f"step_{step:06d}.trch"
        payload = torch.load(path, map_location=device, weights_only=False)
        config = payload["config"]
        model = build_model(config["channels"]).to(device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        maximum = float(config["max_velocity"])
        ss_steps = int(config["ss_steps"])
        with torch.inference_mode():
            for case, data in cached.items():
                raw_network = model(data["network_input"])
                sx, sy, sz = data["low_shape"]
                velocity = maximum * torch.tanh(raw_network[..., :sx, :sy, :sz])
                for alpha in args.alphas:
                    residual_low = exp_velocity(velocity * alpha, ss_steps)
                    residual_full = resize_tensor(
                        residual_low, data["full_shape"]
                    ) * 2.0
                    total = compose(data["initial_full"], residual_full)
                    sampled = sample_points(total, data["fixed_points"])
                    errors = torch.sqrt(
                        (
                            (
                                data["fixed_points"]
                                + sampled
                                - data["moving_points"]
                            )
                            * data["spacing"]
                        )
                        .square()
                        .sum(1)
                        + 1e-8
                    )
                    rows.append(
                        {
                            "step": step,
                            "alpha": alpha,
                            "case": case,
                            "mean_tre_mm": float(errors.mean()),
                        }
                    )
        del model

    candidates = []
    for step in args.steps:
        for alpha in args.alphas:
            selected = [
                row for row in rows if row["step"] == step and row["alpha"] == alpha
            ]
            candidates.append(
                {
                    "checkpoint": f"step_{step:06d}",
                    "alpha": alpha,
                    "mean_tre_mm": sum(row["mean_tre_mm"] for row in selected)
                    / len(selected),
                    "case_tre_mm": {
                        str(row["case"]): row["mean_tre_mm"] for row in selected
                    },
                }
            )
    candidates.sort(key=lambda row: row["mean_tre_mm"])
    baseline = []
    for case, data in cached.items():
        sampled = sample_points(data["initial_full"], data["fixed_points"])
        errors = torch.sqrt(
            (
                (
                    data["fixed_points"] + sampled - data["moving_points"]
                )
                * data["spacing"]
            )
            .square()
            .sum(1)
            + 1e-8
        )
        baseline.append({"case": case, "mean_tre_mm": float(errors.mean())})
    payload = {
        "baseline": {
            "mean_tre_mm": sum(row["mean_tre_mm"] for row in baseline) / len(baseline),
            "case_tre_mm": {
                str(row["case"]): row["mean_tre_mm"] for row in baseline
            },
        },
        "ranked": candidates,
        "selected": candidates[0],
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
