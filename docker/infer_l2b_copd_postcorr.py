#!/usr/bin/env python3
"""Locked COPD candidate: UniGradICON + CorrField + supervised residual SVF."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import nibabel as nib
import numpy as np
import torch

import corrfield_anchor_svf as corrfield
import infer_l2b_copd_fixed as baseline
import postcorr_residual


APP_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = APP_ROOT / "weights" / "unigradicon_copd_step_000400.trch"
DEFAULT_RESIDUAL_WEIGHTS = (
    APP_ROOT / "weights" / "postcorr_landmark_step_000025.trch"
)
DEFAULT_CORRFIELD = APP_ROOT / "third_party" / "Lung250M-4B" / "corrfield"
DEFAULT_CORRFIELD_ALPHA = 1.20
DEFAULT_RESIDUAL_ALPHA = 0.50


def parse_args():
    parser = argparse.ArgumentParser(
        description="Register moving EXP CT to fixed INSP CT."
    )
    parser.add_argument("fixed_insp")
    parser.add_argument("moving_exp")
    parser.add_argument("output_disp")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--residual-weights", default=str(DEFAULT_RESIDUAL_WEIGHTS))
    parser.add_argument("--corrfield-dir", default=str(DEFAULT_CORRFIELD))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--corrfield-alpha", type=float, default=DEFAULT_CORRFIELD_ALPHA)
    parser.add_argument("--residual-alpha", type=float, default=DEFAULT_RESIDUAL_ALPHA)
    return parser.parse_args()


def save_field(path: Path, field: torch.Tensor, reference: nib.Nifti1Image):
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    array = field[0].detach().cpu().numpy().astype(np.float32)
    nib.save(nib.Nifti1Image(array, reference.affine, header), str(path))


def register(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Learn2Breath inference")
    device = torch.device(args.device)
    fixed_path = Path(args.fixed_insp).resolve()
    moving_path = Path(args.moving_exp).resolve()
    output_path = Path(args.output_disp)
    weights = Path(args.weights).resolve()
    residual_weights = Path(args.residual_weights).resolve()
    corrfield_dir = Path(args.corrfield_dir).resolve()
    for path in (weights, residual_weights):
        if not path.is_file():
            raise FileNotFoundError(f"Weights not found: {path}")
    if not corrfield_dir.is_dir():
        raise FileNotFoundError(f"CorrField directory not found: {corrfield_dir}")
    fixed_image, fixed, moving = baseline.validate_inputs(fixed_path, moving_path)
    started = time.time()

    torch.manual_seed(0)
    np.random.seed(0)
    with tempfile.TemporaryDirectory(prefix="l2b_postcorr_svf_") as temporary:
        work = Path(temporary)
        ct_dir = work / "validation" / "ct_data"
        init_dir = work / "initial"
        ct_dir.mkdir(parents=True)
        init_dir.mkdir(parents=True)
        os.symlink(fixed_path, ct_dir / "NLST_case_INSP.nii.gz")
        os.symlink(moving_path, ct_dir / "NLST_case_EXP.nii.gz")

        initial = baseline.unigradicon_initial_field(
            fixed, moving, weights, device
        )
        baseline.save_initial(
            init_dir / "NLST_case_DVF.nii.gz", initial, fixed_image
        )
        del initial
        torch.cuda.empty_cache()

        refine_args = baseline.corrfield_arguments(
            work, corrfield_dir, args.device, (args.corrfield_alpha,)
        )
        modules = corrfield.import_corrfield(corrfield_dir)
        report = corrfield.process_case("case", modules, refine_args, device)
        candidate_report = next(
            row
            for row in report["configurations"][0]["candidates"]
            if abs(row["alpha"] - args.corrfield_alpha) < 1e-8
        )
        corrfield_candidate = (
            work
            / "refined"
            / "case"
            / "anchor"
            / corrfield.alpha_name(args.corrfield_alpha)
            / "NLST_case_DVF.nii.gz"
        )
        initial_full = torch.from_numpy(
            postcorr_residual.load_field(corrfield_candidate)
        )[None].to(device)
        total, residual_report = postcorr_residual.apply_postcorr_residual(
            fixed,
            moving,
            initial_full,
            residual_weights,
            device,
            args.residual_alpha,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output_path.with_name(f".{output_path.name}.tmp.nii.gz")
        save_field(temporary_output, total, fixed_image)
        diagnostics = baseline.validate_output(temporary_output, fixed.shape)
        os.replace(temporary_output, output_path)

    diagnostics.update(
        {
            "output": str(output_path),
            "elapsed_seconds": time.time() - started,
            "corrfield_anchors": report["anchor_report"]["retained"],
            "corrfield_residual_mean": report["anchor_report"]["residual_mean"],
            "corrfield_alpha": args.corrfield_alpha,
            "corrfield_fold_fraction": candidate_report["fold_fraction"],
            "corrfield_jacobian_minimum": candidate_report["jac_min"],
            "postcorr_global_step": residual_report["global_step"],
            "postcorr_alpha": residual_report["alpha"],
            "postcorr_stage": residual_report["stage"],
            "postcorr_residual_rms": residual_report["residual_rms"],
            "postcorr_residual_maximum": residual_report["residual_maximum"],
        }
    )
    print(json.dumps(diagnostics, sort_keys=True), flush=True)


def main():
    register(parse_args())


if __name__ == "__main__":
    main()
