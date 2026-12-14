#!/usr/bin/env python3
"""Evaluate UniGradICON weights and cache native DIR-Lab fields for the matched development comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import itk
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--copd-root", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", type=int, default=(9, 10))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optionally save each channel-first voxel DVF for downstream refinement.",
    )
    return parser.parse_args()


def itk_disp_to_nibabel_chfirst(disp_field_itk, fixed_itk):
    array = np.asarray(itk.array_view_from_image(disp_field_itk), dtype=np.float32)
    if array.shape[-1] != 3:
        if array.shape[0] == 3:
            array = np.moveaxis(array, 0, -1)
        else:
            raise ValueError(f"Unexpected displacement shape: {array.shape}")
    array = array.transpose(2, 1, 0, 3)
    spacing = np.asarray(fixed_itk.GetSpacing(), dtype=np.float32)
    direction = np.asarray(fixed_itk.GetDirection(), dtype=np.float32).reshape(3, 3)
    displacement = (array.reshape(-1, 3) @ direction) / spacing
    return np.moveaxis(displacement.reshape(array.shape), -1, 0).astype(np.float32)


def load_model(weights: Path, device: torch.device):
    import unigradicon

    model = unigradicon.get_unigradicon().to(device)
    state = torch.load(str(weights), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def sample_displacement(displacement: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    coordinates = [points_xyz[:, axis] for axis in range(3)]
    return np.stack(
        [
            map_coordinates(
                displacement[channel], coordinates, order=1, mode="nearest"
            )
            for channel in range(3)
        ],
        axis=1,
    )


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    import unigradicon
    from icon_registration import itk_wrapper

    device = torch.device(args.device)
    model = load_model(args.weights, device)
    rows = []
    for case in args.cases:
        fixed_path = args.copd_root / f"COPD_{case:04d}_INSP.nii.gz"
        moving_path = args.copd_root / f"COPD_{case:04d}_EXP.nii.gz"
        fixed_nib = nib.load(str(fixed_path))
        spacing = np.asarray(fixed_nib.header.get_zooms()[:3], dtype=np.float64)
        fixed_itk = itk.imread(str(fixed_path))
        moving_itk = itk.imread(str(moving_path))
        fixed_preprocessed = unigradicon.preprocess(fixed_itk, modality="ct")
        moving_preprocessed = unigradicon.preprocess(moving_itk, modality="ct")
        started = time.time()
        with torch.inference_mode():
            phi_ab, _ = itk_wrapper.register_pair(
                model, moving_preprocessed, fixed_preprocessed, finetune_steps=None
            )
        field = itk.transform_to_displacement_field_filter(
            phi_ab, reference_image=fixed_itk, use_reference_image=True
        )
        displacement = itk_disp_to_nibabel_chfirst(field, fixed_itk)
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output_path = args.output_dir / f"NLST_{9000 + case:04d}_DVF.nii.gz"
            header = fixed_nib.header.copy()
            header.set_data_dtype(np.float32)
            nib.save(
                nib.Nifti1Image(displacement, fixed_nib.affine, header),
                str(output_path),
            )

        raw_case = args.raw_root / f"copd{case}"
        fixed_landmarks = np.loadtxt(
            raw_case / f"copd{case}_300_iBH_xyz_r1.txt", dtype=np.float64
        )
        moving_landmarks = np.loadtxt(
            raw_case / f"copd{case}_300_eBH_xyz_r1.txt", dtype=np.float64
        )
        if fixed_landmarks.shape != moving_landmarks.shape:
            raise RuntimeError(
                f"Landmark mismatch for case {case}: "
                f"{fixed_landmarks.shape} vs {moving_landmarks.shape}"
            )
        initial_mm = np.linalg.norm(
            (moving_landmarks - fixed_landmarks) * spacing[None], axis=1
        )
        conventions = {}
        for label, offset in (("coordinates_as_given", 0.0), ("one_based_minus_one", 1.0)):
            fixed_voxel = fixed_landmarks - offset
            moving_voxel = moving_landmarks - offset
            sampled = sample_displacement(displacement, fixed_voxel)
            predicted_moving = fixed_voxel + sampled
            error_mm = np.linalg.norm(
                (predicted_moving - moving_voxel) * spacing[None], axis=1
            )
            conventions[label] = summarize(error_mm)
        row = {
            "case": case,
            "n_landmarks": int(fixed_landmarks.shape[0]),
            "spacing_xyz_mm": spacing.tolist(),
            "initial_displacement_mm": summarize(initial_mm),
            "tre_mm": conventions,
            "elapsed_seconds": time.time() - started,
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    aggregate = {}
    for label in ("coordinates_as_given", "one_based_minus_one"):
        values = []
        for row in rows:
            # Equal case weighting matches the common DIR-Lab reporting style.
            values.append(row["tre_mm"][label]["mean"])
        aggregate[label] = {"mean_case_tre_mm": float(np.mean(values))}
    payload = {
        "weights": str(args.weights),
        "cases": rows,
        "aggregate": aggregate,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": aggregate}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
