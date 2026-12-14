#!/usr/bin/env python3
"""Score precomputed channel-first voxel DVFs on DIR-Lab COPD landmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def load_field(path: Path) -> np.ndarray:
    field = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if field.ndim != 4 or not np.isfinite(field).all():
        raise ValueError(f"Expected a finite 4D displacement field in {path}")
    if field.shape[0] == 3:
        return field
    if field.shape[-1] == 3:
        return np.moveaxis(field, -1, 0)
    raise ValueError(f"Unexpected displacement shape: {field.shape}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--copd-root", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", type=int, default=(9, 10))
    parser.add_argument("--json-out", required=True, type=Path)
    args = parser.parse_args()

    if len(set(args.cases)) != len(args.cases) or not set(args.cases) <= set(range(1, 11)):
        parser.error("Provide distinct DIR-Lab case numbers between 1 and 10")
    rows = []
    all_errors = []
    for case in args.cases:
        subject = 9000 + case
        field = load_field(args.pred_dir / f"NLST_{subject:04d}_DVF.nii.gz")
        fixed_path = args.copd_root / f"COPD_{case:04d}_INSP.nii.gz"
        fixed_image = nib.load(str(fixed_path))
        if field.shape[1:] != fixed_image.shape:
            raise ValueError(f"Expected a native INSP grid for case {case}")
        spacing = np.asarray(fixed_image.header.get_zooms()[:3])
        raw_case = args.raw_root / f"copd{case}"
        fixed = np.loadtxt(raw_case / f"copd{case}_300_iBH_xyz_r1.txt") - 1.0
        moving = np.loadtxt(raw_case / f"copd{case}_300_eBH_xyz_r1.txt") - 1.0
        for pts in (fixed, moving):
            if (pts.shape != (300, 3) or not np.isfinite(pts).all()
                    or np.any(pts < 0) or np.any(pts >= fixed_image.shape)):
                raise ValueError(f"Invalid one-based landmarks for case {case}")
        sampled = np.stack(
            [
                map_coordinates(
                    field[channel],
                    [fixed[:, 0], fixed[:, 1], fixed[:, 2]],
                    order=1,
                    mode="nearest",
                )
                for channel in range(3)
            ],
            axis=1,
        )
        error = np.linalg.norm(((fixed + sampled) - moving) * spacing[None], axis=1)
        all_errors.append(error)
        rows.append({"case": case, "n": len(error), "tre_mm": summarize(error)})
    aggregate = summarize(np.concatenate(all_errors))
    # Keep the historical pooled landmark summary for backwards compatibility.
    # Our paper reports population SD across subjects, not across landmarks.
    subject_summary = summarize(np.array([row["tre_mm"]["mean"] for row in rows]))
    payload = {
        "pred_dir": str(args.pred_dir), "cases": rows, "aggregate": aggregate,
        "subject_summary": subject_summary,
        "units": "mm",
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
