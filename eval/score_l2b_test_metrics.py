#!/usr/bin/env python3
"""Local diagnostic metrics for annotated NLST pairs on the challenge grid.

Surface distances are pooled in both directions. The costophrenic region is
an approximation, and the folding measure uses centered differences.
The private COPDGene test metrics can only be computed by the organizers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

from score_l2b import (
    FULL_SIZE,
    LOBE_LABELS,
    SpatialTransformer,
    compute_lobe_dice_scores,
    load_disp,
)
from score_l2b_official_exact import exact_folding_percent


def binary_surface(mask):
    return mask & ~ndimage.binary_erosion(mask, iterations=1)


def costophrenic_roi(mask):
    labels, number = ndimage.label(mask)
    sizes = np.bincount(labels.ravel()) if number else np.zeros(1)
    if len(sizes):
        sizes[0] = 0
    components = [labels == value for value in np.argsort(sizes)[-2:] if value]
    roi = np.zeros_like(mask, dtype=bool)
    indices = np.indices(mask.shape)
    midline = (mask.shape[0] - 1) / 2.0
    for component in components:
        points = np.argwhere(component)
        lo, hi = points.min(0), points.max(0)
        caudal_max = int(np.ceil(lo[2] + 0.25 * (hi[2] - lo[2] + 1)))
        width = hi[0] - lo[0] + 1
        if points[:, 0].mean() < midline:
            lateral = indices[0] <= lo[0] + 0.40 * width
        else:
            lateral = indices[0] >= hi[0] - 0.40 * width
        roi |= ndimage.binary_dilation(component, iterations=3) & lateral & (indices[2] <= caudal_max)
    return roi


def surface_metrics(fixed_surface, moving_surface, spacing, fixed_roi=None, moving_roi=None):
    fixed_surface = fixed_surface.astype(bool)
    moving_surface = moving_surface.astype(bool)
    if fixed_roi is None:
        fixed_roi = np.ones_like(fixed_surface, dtype=bool)
    if moving_roi is None:
        moving_roi = fixed_roi
    first = fixed_surface & fixed_roi
    second = moving_surface & moving_roi
    if not first.any() or not second.any() or not fixed_surface.any() or not moving_surface.any():
        raise ValueError("Empty surface or ROI, cannot compute local ASD/HD95")
    distance_to_moving = ndimage.distance_transform_edt(~moving_surface, sampling=spacing)
    distance_to_fixed = ndimage.distance_transform_edt(~fixed_surface, sampling=spacing)
    distances = np.concatenate((distance_to_moving[first], distance_to_fixed[second]))
    return {"asd": float(distances.mean()), "hd95": float(np.quantile(distances, 0.95))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--val-root", required=True)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--json-out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    transformer = SpatialTransformer(FULL_SIZE, mode="nearest").to(device)
    root = Path(args.val_root).expanduser()
    pred_dir = Path(args.pred_dir).expanduser()
    if len(set(args.subjects)) != len(args.subjects):
        parser.error("Duplicate subjects")
    rows = []
    for subject in args.subjects:
        fixed_lobe = np.asarray(nib.load(str(root / "seg_net" / f"NLST_{subject}_INSP_lobe.nii.gz")).dataobj)
        moving_lobe = np.asarray(nib.load(str(root / "seg_net" / f"NLST_{subject}_EXP_lobe.nii.gz")).dataobj, dtype=np.float32)
        fixed_fissure = np.asarray(nib.load(str(root / "seg_net" / f"NLST_{subject}_INSP_fissure.nii.gz")).dataobj)
        moving_fissure = np.asarray(nib.load(str(root / "seg_net" / f"NLST_{subject}_EXP_fissure.nii.gz")).dataobj, dtype=np.float32)
        if not all(arr.shape == FULL_SIZE for arr in (fixed_lobe, moving_lobe, fixed_fissure, moving_fissure)):
            raise ValueError(f"Unexpected annotation grid for {subject}")
        if not all(np.isfinite(arr).all() for arr in (fixed_fissure, moving_lobe, moving_fissure)):
            raise ValueError(f"Non-finite annotation for {subject}")
        fixed_fissure = fixed_fissure > 0
        disp = load_disp(pred_dir / f"NLST_{subject}_DVF.nii.gz", device)
        with torch.inference_mode():
            warped_lobe = transformer(
                torch.from_numpy(moving_lobe)[None, None].to(device), disp
            )[0, 0].round().cpu().numpy()
            warped_fissure = transformer(
                torch.from_numpy(moving_fissure)[None, None].to(device), disp
            )[0, 0].cpu().numpy() > 0.5

        lobe_scores = compute_lobe_dice_scores(fixed_lobe, warped_lobe, LOBE_LABELS)
        fixed_lung = np.isin(fixed_lobe, LOBE_LABELS)
        warped_lung = np.isin(warped_lobe, LOBE_LABELS)
        spacing = (1.5, 1.5, 1.5)
        fissure = surface_metrics(fixed_fissure, warped_fissure, spacing)
        roi = costophrenic_roi(fixed_lung)
        costophrenic = surface_metrics(
            binary_surface(fixed_lung), binary_surface(warped_lung), spacing, roi, roi
        )
        disp_np = disp[0].cpu().numpy()
        folding = exact_folding_percent(disp_np, fixed_lobe)
        row = {
            "subject": subject,
            "lobe_dsc": float(np.mean(list(lobe_scores.values()))),
            "lobe_dice": lobe_scores,
            "fissure_asd_mm": fissure["asd"],
            "fissure_hd95_mm": fissure["hd95"],
            "folding_percent": folding,
            "adjusted_folding_percent": max(folding - 0.005, 0.0),
            "costophrenic_asd_mm": costophrenic["asd"],
            "costophrenic_hd95_mm": costophrenic["hd95"],
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)

    keys = (
        "lobe_dsc",
        "fissure_asd_mm",
        "fissure_hd95_mm",
        "folding_percent",
        "adjusted_folding_percent",
        "costophrenic_asd_mm",
        "costophrenic_hd95_mm",
    )
    summary = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    deviations = {key: float(np.std([row[key] for row in rows])) for key in keys}
    output = {
        "n": len(rows),
        "costophrenic_roi": "caudal 25% x lateral 40% per fixed lung; local approximation",
        "cases": rows,
        "mean": summary,
        "subject_std": deviations,
    }
    path = Path(args.json_out).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
