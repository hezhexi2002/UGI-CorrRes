#!/usr/bin/env python3
"""Local reconstruction checked against archived NLST validation submissions.

We count non-positive centered Jacobian determinants inside the fixed lobe
mask after cropping one voxel on each face. This is a validation diagnostic.
The organizers evaluate hidden COPDGene cases separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from score_l2b import (
    FULL_SIZE,
    SpatialTransformer,
    case_subjects,
    compute_lobe_dice_scores,
    load_disp,
)


def central_jacobian_determinant(displacement: np.ndarray) -> np.ndarray:
    """Return det(I + grad(u)) on the one-voxel-cropped interior.

    ``displacement`` is channel-first ``[3, X, Y, Z]`` in voxel units.  The
    component/axis convention matches the official warp and numpy.gradient.
    Computing only interior centered differences avoids materializing edge
    gradients that the scorer discards.
    """
    if displacement.ndim != 4 or displacement.shape[0] != 3:
        raise ValueError(f"Expected [3,X,Y,Z] displacement, got {displacement.shape}")

    u = displacement
    dx = 0.5 * (u[:, 2:, 1:-1, 1:-1] - u[:, :-2, 1:-1, 1:-1])
    dy = 0.5 * (u[:, 1:-1, 2:, 1:-1] - u[:, 1:-1, :-2, 1:-1])
    dz = 0.5 * (u[:, 1:-1, 1:-1, 2:] - u[:, 1:-1, 1:-1, :-2])

    j00, j01, j02 = 1.0 + dx[0], dy[0], dz[0]
    j10, j11, j12 = dx[1], 1.0 + dy[1], dz[1]
    j20, j21, j22 = dx[2], dy[2], 1.0 + dz[2]
    return (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )


def exact_folding_percent(displacement: np.ndarray, fixed_lobe: np.ndarray) -> float:
    if displacement.shape[1:] != fixed_lobe.shape or not np.isfinite(displacement).all():
        raise ValueError("Expected a finite displacement on the fixed grid")
    determinant = central_jacobian_determinant(displacement)
    if not np.isfinite(determinant).all():
        raise ValueError("Non-finite Jacobian determinant")
    lung = fixed_lobe[1:-1, 1:-1, 1:-1] > 0
    denominator = int(lung.sum())
    if denominator == 0:
        raise ValueError("Fixed lobe mask is empty")
    return float(np.count_nonzero((determinant <= 0.0) & lung) / denominator * 100.0)


def score_case(
    subject: str,
    pred_dir: Path,
    ct_dir: Path,
    seg_dir: Path,
    spatial_transformer: SpatialTransformer,
    device: torch.device,
) -> dict:
    del ct_dir  # retained for CLI compatibility with code/score_l2b.py
    pred_path = pred_dir / f"NLST_{subject}_DVF.nii.gz"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing DVF: {pred_path}")

    displacement = load_disp(pred_path, device)
    fixed_lobe = nib.load(
        str(seg_dir / f"NLST_{subject}_INSP_lobe.nii.gz")
    ).get_fdata(dtype=np.float32)
    moving_lobe = nib.load(
        str(seg_dir / f"NLST_{subject}_EXP_lobe.nii.gz")
    ).get_fdata(dtype=np.float32)

    if (fixed_lobe.shape != FULL_SIZE or moving_lobe.shape != FULL_SIZE
            or not np.isfinite(moving_lobe).all()):
        raise ValueError(f"Invalid NLST labels for subject {subject}")
    moving = torch.from_numpy(moving_lobe).to(device)[None, None]
    with torch.inference_mode():
        warped = spatial_transformer(moving, displacement)[0, 0]
    warped_lobe = torch.round(warped).cpu().numpy()
    lobe_dice = compute_lobe_dice_scores(fixed_lobe, warped_lobe)
    mean_dsc = float(np.mean(list(lobe_dice.values())))
    folding = exact_folding_percent(displacement[0].cpu().numpy(), fixed_lobe)
    return {
        "subject": subject,
        "mean_dsc": mean_dsc,
        "lobe_dice": lobe_dice,
        "folding_percent": folding,
        "composite": mean_dsc - folding / 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--val-root", required=True)
    parser.add_argument("--scorer-dir", help="Deprecated, accepted for compatibility only.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out")
    args = parser.parse_args()

    device = torch.device(args.device)
    transformer = SpatialTransformer(FULL_SIZE, mode="nearest").to(device).eval()
    val_root = Path(args.val_root).expanduser()
    ct_dir, seg_dir, subjects = case_subjects(val_root)
    if args.subjects:
        requested = set(args.subjects)
        if requested - set(subjects):
            parser.error(f"Unknown subjects: {sorted(requested - set(subjects))}")
        subjects = [subject for subject in subjects if subject in requested]
    if args.limit:
        subjects = subjects[: args.limit]

    pred_dir = Path(args.pred_dir).expanduser()
    rows = []
    for subject in subjects:
        row = score_case(
            subject, pred_dir, ct_dir, seg_dir, transformer, device
        )
        rows.append(row)
        print(
            f"NLST_{subject}  DSC={row['mean_dsc']:.8f}  "
            f"fold={row['folding_percent']:.8f}%  comp={row['composite']:.8f}",
            flush=True,
        )

    if not rows:
        parser.error("No subjects scored. Check --val-root and --subjects.")

    mean_dsc = float(np.mean([row["mean_dsc"] for row in rows]))
    folding = float(np.mean([row["folding_percent"] for row in rows]))
    composite = mean_dsc - folding / 100.0
    payload = {
        "formula": "mean_dsc - folding_percent / 100",
        "folding_implementation": "centered determinant, crop 1, fixed lobe mask",
        "cases": rows,
        "mean_dsc": mean_dsc,
        "folding_percent": folding,
        "composite": composite,
        "n": len(rows),
    }
    print("-" * 72)
    print(
        f"MEAN  DSC={mean_dsc:.8f}  fold={folding:.8f}%  "
        f"comp={composite:.8f}  (N={len(rows)})"
    )
    if args.json_out:
        output = Path(args.json_out).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
