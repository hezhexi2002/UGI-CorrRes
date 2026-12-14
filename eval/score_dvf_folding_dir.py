#!/usr/bin/env python3
"""Measure centered-Jacobian folding for variable-shape channel-first DVFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def folding(path: Path, slab_size: int) -> dict:
    field = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if field.ndim != 4 or field.shape[0] != 3:
        raise ValueError(f"Expected [3,X,Y,Z], got {field.shape}: {path}")
    _, sx, sy, sz = field.shape
    if slab_size < 1 or min(sx, sy, sz) < 3 or not np.isfinite(field).all():
        raise ValueError(f"Expected a finite volume, interior voxels and positive slab size: {path}")
    folded = 0
    total = 0
    minimum = np.inf
    for start in range(1, sx - 1, slab_size):
        stop = min(start + slab_size, sx - 1)
        dx = 0.5 * (
            field[:, start + 1 : stop + 1, 1:-1, 1:-1]
            - field[:, start - 1 : stop - 1, 1:-1, 1:-1]
        )
        dy = 0.5 * (
            field[:, start:stop, 2:, 1:-1]
            - field[:, start:stop, :-2, 1:-1]
        )
        dz = 0.5 * (
            field[:, start:stop, 1:-1, 2:]
            - field[:, start:stop, 1:-1, :-2]
        )
        j00, j01, j02 = 1.0 + dx[0], dy[0], dz[0]
        j10, j11, j12 = dx[1], 1.0 + dy[1], dz[1]
        j20, j21, j22 = dx[2], dy[2], 1.0 + dz[2]
        determinant = (
            j00 * (j11 * j22 - j12 * j21)
            - j01 * (j10 * j22 - j12 * j20)
            + j02 * (j10 * j21 - j11 * j20)
        )
        if not np.isfinite(determinant).all():
            raise ValueError(f"Non-finite Jacobian in {path}")
        folded += int(np.count_nonzero(determinant <= 0.0))
        total += int(determinant.size)
        minimum = min(minimum, float(determinant.min()))
    return {
        "path": str(path),
        "shape": list(field.shape),
        "folded_voxels": folded,
        "interior_voxels": total,
        "fold_fraction": folded / total,
        "fold_percent": 100.0 * folded / total,
        "jacobian_minimum": minimum,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--slab-size", type=int, default=4)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        {"subject": subject, **folding(args.pred_dir / f"NLST_{subject}_DVF.nii.gz", args.slab_size)}
        for subject in args.subjects
    ]
    payload = {
        "cases": rows,
        "mean_fold_fraction": float(np.mean([row["fold_fraction"] for row in rows])),
        "mean_fold_percent": float(np.mean([row["fold_percent"] for row in rows])),
        "maximum_case_fold_fraction": max(row["fold_fraction"] for row in rows),
        "minimum_jacobian": min(row["jacobian_minimum"] for row in rows),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
