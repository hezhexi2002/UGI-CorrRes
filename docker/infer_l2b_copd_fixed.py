#!/usr/bin/env python3
"""COPD-adapted single-pair inference with fixed high-strength CorrField."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

import corrfield_anchor_svf as corrfield


APP_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = APP_ROOT / "weights" / "unigradicon_copd_step_000400.trch"
DEFAULT_CORRFIELD = APP_ROOT / "third_party" / "Lung250M-4B" / "corrfield"
DEFAULT_ALPHA = 1.20


def parse_args():
    parser = argparse.ArgumentParser(
        description="Register moving EXP CT to fixed INSP CT."
    )
    parser.add_argument("fixed_insp")
    parser.add_argument("moving_exp")
    parser.add_argument("output_disp")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--corrfield-dir", default=str(DEFAULT_CORRFIELD))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    return parser.parse_args()


def normalize_unigradicon_ct(array_xyz: np.ndarray) -> np.ndarray:
    return np.clip((array_xyz.astype(np.float32) + 1000.0) / 2000.0, 0.0, 1.0)


def model_tensor(array_xyz: np.ndarray, size) -> torch.Tensor:
    array_zyx = normalize_unigradicon_ct(array_xyz).transpose(2, 1, 0)
    tensor = torch.from_numpy(np.ascontiguousarray(array_zyx))[None, None]
    return F.interpolate(tensor, size=size, mode="trilinear", align_corners=False)


def normalized_map_to_native_xyz_dvf(
    coordinate_map: torch.Tensor,
    identity_map: torch.Tensor,
    native_xyz_shape,
) -> torch.Tensor:
    native_zyx_shape = tuple(reversed(tuple(int(v) for v in native_xyz_shape)))
    displacement_zyx = F.interpolate(
        coordinate_map - identity_map,
        size=native_zyx_shape,
        mode="trilinear",
        align_corners=True,
    )
    scale = torch.tensor(
        [value - 1 for value in native_zyx_shape],
        device=displacement_zyx.device,
        dtype=displacement_zyx.dtype,
    ).view(1, 3, 1, 1, 1)
    displacement_zyx = displacement_zyx * scale
    return displacement_zyx.flip(1).permute(0, 1, 4, 3, 2)


def load_unigradicon(weights: Path, device: torch.device):
    import unigradicon

    model = unigradicon.make_network(
        unigradicon.input_shape,
        include_last_step=True,
    ).to(device)
    state = torch.load(str(weights), map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def unigradicon_initial_field(
    fixed: np.ndarray,
    moving: np.ndarray,
    weights: Path,
    device: torch.device,
) -> torch.Tensor:
    model = load_unigradicon(weights, device)
    input_shape = tuple(int(value) for value in model.input_shape[2:])
    fixed_input = model_tensor(fixed, input_shape).to(device)
    moving_input = model_tensor(moving, input_shape).to(device)
    with torch.inference_mode():
        model(moving_input, fixed_input)
        initial = normalized_map_to_native_xyz_dvf(
            model.phi_AB_vectorfield,
            model.identity_map,
            fixed.shape,
        ).float()
    del model, fixed_input, moving_input
    torch.cuda.empty_cache()
    return initial


def corrfield_arguments(work: Path, corrfield_dir: Path, device: str, alphas):
    return SimpleNamespace(
        val_root=str(work / "validation"),
        init_pred_dir=str(work / "initial"),
        corrfield_dir=str(corrfield_dir),
        output_dir=str(work / "refined"),
        subjects=["case"],
        downsample_factor=2,
        search_radius=5,
        keypoint_spacing=3,
        patch_radius=3,
        alpha=2.5,
        beta=150.0,
        gamma=5.0,
        foerstner_sigma=1.4,
        mind_sigma=1.0,
        control_size=(28, 24, 28),
        iterations=80,
        lr=0.05,
        ss_steps=6,
        anchor_weight=1.0,
        image_weight=0.20,
        boundary_weight=0.02,
        costophrenic_weight=0.10,
        smooth_weight=0.01,
        jac_weight=0.5,
        magnitude_weight=0.002,
        jac_min=0.05,
        distance_clip=8.0,
        alphas=tuple(alphas),
        configs=("anchor",),
        device=device,
    )


def validate_inputs(fixed_path: Path, moving_path: Path):
    fixed_image = nib.load(str(fixed_path))
    moving_image = nib.load(str(moving_path))
    fixed = np.asarray(fixed_image.dataobj, dtype=np.float32)
    moving = np.asarray(moving_image.dataobj, dtype=np.float32)
    if fixed.ndim != 3 or moving.ndim != 3:
        raise ValueError(f"Expected 3D CT volumes, got {fixed.shape} and {moving.shape}")
    if fixed.shape != moving.shape:
        raise ValueError(f"Input shape mismatch: {fixed.shape} vs {moving.shape}")
    if not np.isfinite(fixed).all() or not np.isfinite(moving).all():
        raise ValueError("Input CT contains non-finite values")
    return fixed_image, fixed, moving


def save_initial(path: Path, field: torch.Tensor, reference: nib.Nifti1Image):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    array = field[0].detach().cpu().numpy().astype(np.float32)
    nib.save(nib.Nifti1Image(array, reference.affine, header), str(path))


def validate_output(path: Path, fixed_shape):
    image = nib.load(str(path))
    field = np.asarray(image.dataobj, dtype=np.float32)
    expected = (3, *tuple(int(value) for value in fixed_shape))
    if field.shape != expected:
        raise ValueError(f"Output field shape is {field.shape}, expected {expected}")
    if field.dtype != np.float32 or not np.isfinite(field).all():
        raise ValueError("Output field must be finite float32")
    return {
        "shape": list(field.shape),
        "dtype": str(field.dtype),
        "maximum_displacement_voxels": float(
            np.linalg.norm(field, axis=0).max()
        ),
    }


def register(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Learn2Breath inference")
    device = torch.device(args.device)
    fixed_path = Path(args.fixed_insp).resolve()
    moving_path = Path(args.moving_exp).resolve()
    output_path = Path(args.output_disp)
    weights = Path(args.weights).resolve()
    corrfield_dir = Path(args.corrfield_dir).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not corrfield_dir.is_dir():
        raise FileNotFoundError(f"CorrField directory not found: {corrfield_dir}")
    fixed_image, fixed, moving = validate_inputs(fixed_path, moving_path)
    started = time.time()

    torch.manual_seed(0)
    np.random.seed(0)
    with tempfile.TemporaryDirectory(prefix="l2b_corrfield_svf_") as temporary:
        work = Path(temporary)
        ct_dir = work / "validation" / "ct_data"
        init_dir = work / "initial"
        ct_dir.mkdir(parents=True)
        init_dir.mkdir(parents=True)
        os.symlink(fixed_path, ct_dir / "NLST_case_INSP.nii.gz")
        os.symlink(moving_path, ct_dir / "NLST_case_EXP.nii.gz")

        initial = unigradicon_initial_field(fixed, moving, weights, device)
        save_initial(init_dir / "NLST_case_DVF.nii.gz", initial, fixed_image)
        del initial
        torch.cuda.empty_cache()

        refine_args = corrfield_arguments(
            work, corrfield_dir, args.device, (args.alpha,)
        )
        modules = corrfield.import_corrfield(corrfield_dir)
        report = corrfield.process_case("case", modules, refine_args, device)
        residual_mean = report["anchor_report"]["residual_mean"]
        candidate_report = next(
            row
            for row in report["configurations"][0]["candidates"]
            if abs(row["alpha"] - args.alpha) < 1e-8
        )
        candidate = (
            work
            / "refined"
            / "case"
            / "anchor"
            / corrfield.alpha_name(args.alpha)
            / "NLST_case_DVF.nii.gz"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output_path.with_name(f".{output_path.name}.tmp.nii.gz")
        shutil.copyfile(candidate, temporary_output)
        diagnostics = validate_output(temporary_output, fixed.shape)
        os.replace(temporary_output, output_path)

    diagnostics.update(
        {
            "output": str(output_path),
            "elapsed_seconds": time.time() - started,
            "corrfield_anchors": report["anchor_report"]["retained"],
            "corrfield_residual_mean": residual_mean,
            "corrfield_alpha": args.alpha,
            "corrfield_fold_fraction": candidate_report["fold_fraction"],
            "corrfield_jacobian_minimum": candidate_report["jac_min"],
            "corrfield_anchor_error_mean": candidate_report["anchor_error_mean"],
            "corrfield_keypoint_spacing": refine_args.keypoint_spacing,
            "corrfield_patch_radius": refine_args.patch_radius,
        }
    )
    print(json.dumps(diagnostics, sort_keys=True), flush=True)


def main():
    register(parse_args())


if __name__ == "__main__":
    main()
