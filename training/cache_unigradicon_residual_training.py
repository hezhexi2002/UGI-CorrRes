#!/usr/bin/env python3
"""Cache official CT pairs and frozen UniGradICON fields for residual training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from residual_svf_utils import (
    array_to_low_tensor,
    estimate_lung_mask,
    load_native_ct,
    normalize_ct,
    normalized_map_to_low_native_xyz_dvf,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subject-list")
    parser.add_argument("--low-shape", nargs=3, type=int, default=(112, 96, 112))
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_model(weights: Path, device: torch.device):
    import unigradicon

    model = unigradicon.get_unigradicon().to(device)
    state = torch.load(str(weights), map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def model_tensor(array_xyz: np.ndarray, size) -> torch.Tensor:
    array_zyx = normalize_ct(array_xyz).transpose(2, 1, 0)
    tensor = torch.from_numpy(np.ascontiguousarray(array_zyx))[None, None]
    return F.interpolate(tensor, size=size, mode="trilinear", align_corners=False)


def selected_subjects(root: Path, subject_list: str | None) -> list[str]:
    available = sorted(path.name.split("_")[1] for path in root.glob("NLST_*_INSP.nii.gz"))
    if not subject_list:
        return available
    wanted = [line.strip() for line in Path(subject_list).read_text().splitlines() if line.strip()]
    missing = set(wanted) - set(available)
    if missing:
        raise ValueError(f"Unknown training subjects: {sorted(missing)}")
    return wanted


def main():
    args = parse_args()
    root = Path(args.training_root).expanduser()
    output = Path(args.output_dir).expanduser()
    cases = output / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(Path(args.weights).expanduser(), device)
    input_shape = tuple(int(value) for value in model.input_shape[2:])
    low_shape = tuple(args.low_shape)
    subjects = selected_subjects(root, args.subject_list)
    started = time.time()
    manifest = []

    for index, subject in enumerate(subjects, 1):
        destination = cases / f"NLST_{subject}.npz"
        if destination.exists() and destination.stat().st_size > 0:
            print(f"[{index}/{len(subjects)}] SKIP {subject}", flush=True)
            manifest.append({"subject": subject, "path": str(destination)})
            continue
        fixed, _ = load_native_ct(root / f"NLST_{subject}_INSP.nii.gz")
        moving, _ = load_native_ct(root / f"NLST_{subject}_EXP.nii.gz")
        if fixed.shape != moving.shape:
            raise ValueError(f"Shape mismatch for {subject}: {fixed.shape} vs {moving.shape}")
        fixed_input = model_tensor(fixed, input_shape).to(device)
        moving_input = model_tensor(moving, input_shape).to(device)
        with torch.inference_mode():
            model(moving_input, fixed_input)
            initial_ab = normalized_map_to_low_native_xyz_dvf(
                model.phi_AB_vectorfield, model.identity_map, low_shape
            ).cpu()
            initial_ba = normalized_map_to_low_native_xyz_dvf(
                model.phi_BA_vectorfield, model.identity_map, low_shape
            ).cpu()
        fixed_low = array_to_low_tensor(normalize_ct(fixed), low_shape).numpy()
        moving_low = array_to_low_tensor(normalize_ct(moving), low_shape).numpy()
        fixed_mask = array_to_low_tensor(
            estimate_lung_mask(fixed).astype(np.float32), low_shape, mode="nearest"
        ).numpy()
        moving_mask = array_to_low_tensor(
            estimate_lung_mask(moving).astype(np.float32), low_shape, mode="nearest"
        ).numpy()
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            fixed=fixed_low.astype(np.float16),
            moving=moving_low.astype(np.float16),
            fixed_mask=fixed_mask.astype(np.uint8),
            moving_mask=moving_mask.astype(np.uint8),
            initial_ab=initial_ab.squeeze(0).numpy().astype(np.float16),
            initial_ba=initial_ba.squeeze(0).numpy().astype(np.float16),
        )
        temporary.replace(destination)
        manifest.append({"subject": subject, "path": str(destination)})
        print(
            f"[{index}/{len(subjects)}] DONE {subject} size={destination.stat().st_size} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )

    report = {
        "training_root": str(root),
        "weights": str(Path(args.weights).expanduser()),
        "input_shape_zyx": list(input_shape),
        "low_shape_xyz": list(low_shape),
        "number_of_subjects": len(manifest),
        "subjects": manifest,
        "contains_labels": False,
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
