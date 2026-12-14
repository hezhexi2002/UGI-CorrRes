#!/usr/bin/env python3
"""Convert DIR-Lab COPDgene raw IMG pairs to geometry-checked NIfTI files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np


CASE_METADATA = {
    1: {"shape_xyz": (512, 512, 121), "spacing_xyz": (0.625, 0.625, 2.5)},
    2: {"shape_xyz": (512, 512, 102), "spacing_xyz": (0.645, 0.645, 2.5)},
    3: {"shape_xyz": (512, 512, 126), "spacing_xyz": (0.652, 0.652, 2.5)},
    4: {"shape_xyz": (512, 512, 126), "spacing_xyz": (0.590, 0.590, 2.5)},
    5: {"shape_xyz": (512, 512, 131), "spacing_xyz": (0.647, 0.647, 2.5)},
    6: {"shape_xyz": (512, 512, 119), "spacing_xyz": (0.633, 0.633, 2.5)},
    7: {"shape_xyz": (512, 512, 112), "spacing_xyz": (0.625, 0.625, 2.5)},
    8: {"shape_xyz": (512, 512, 115), "spacing_xyz": (0.586, 0.586, 2.5)},
    9: {"shape_xyz": (512, 512, 116), "spacing_xyz": (0.664, 0.664, 2.5)},
    10: {"shape_xyz": (512, 512, 135), "spacing_xyz": (0.742, 0.742, 2.5)},
}

PHASES = {"INSP": "iBH", "EXP": "eBH"}
RESCALE_INTERCEPT = -1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save_nifti(image: nib.Nifti1Image, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp.nii.gz")
    nib.save(image, str(temporary))
    os.replace(temporary, destination)


def load_landmarks(path: Path, shape_xyz: tuple[int, int, int]) -> dict[str, object]:
    points = np.loadtxt(path, dtype=np.float64)
    if points.shape != (300, 3) or not np.isfinite(points).all():
        raise RuntimeError(f"Expected 300 finite XYZ coordinates, got shape {points.shape}: {path}")
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    # The distributed coordinates are one-based.
    if np.any(minimum < 1) or np.any(maximum > np.asarray(shape_xyz)):
        raise RuntimeError(
            f"Landmarks outside image bounds for {path}: min={minimum}, max={maximum}"
        )
    return {
        "file": path.name,
        "count": int(points.shape[0]),
        "min_xyz": minimum.tolist(),
        "max_xyz": maximum.tolist(),
        "sha256": sha256(path),
    }


def convert_phase(
    raw_path: Path,
    output_path: Path,
    shape_xyz: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
) -> dict[str, object]:
    expected_voxels = int(np.prod(shape_xyz))
    raw = np.fromfile(raw_path, dtype="<i2")
    if raw.size != expected_voxels:
        raise RuntimeError(
            f"Voxel count mismatch for {raw_path}: {raw.size} != {expected_voxels}"
        )

    # DIR-Lab stores slice-major [Z,Y,X] signed 16-bit values. The GE CT pixel
    # values still carry the DICOM rescale intercept, so convert them to HU.
    raw_zyx = raw.reshape(shape_xyz[2], shape_xyz[1], shape_xyz[0])
    hu_xyz = raw_zyx.transpose(2, 1, 0).astype(np.int32) + RESCALE_INTERCEPT
    if hu_xyz.min() < np.iinfo(np.int16).min or hu_xyz.max() > np.iinfo(np.int16).max:
        raise RuntimeError(f"HU range does not fit int16 for {raw_path}")
    hu_xyz = hu_xyz.astype(np.int16)

    affine = np.diag([*spacing_xyz, 1.0]).astype(np.float64)
    image = nib.Nifti1Image(hu_xyz, affine)
    image.header.set_data_dtype(np.int16)
    image.header.set_xyzt_units("mm")
    image.header.set_zooms(spacing_xyz)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    atomic_save_nifti(image, output_path)

    check = nib.load(str(output_path))
    if check.shape != shape_xyz:
        raise RuntimeError(f"Saved shape mismatch for {output_path}: {check.shape}")
    if not np.allclose(check.header.get_zooms()[:3], spacing_xyz, atol=1e-6):
        raise RuntimeError(
            f"Saved spacing mismatch for {output_path}: {check.header.get_zooms()[:3]}"
        )

    raw_percentiles = np.percentile(raw, [0.1, 1, 50, 99, 99.9])
    hu_percentiles = raw_percentiles + RESCALE_INTERCEPT
    return {
        "raw_file": raw_path.name,
        "nifti_file": output_path.name,
        "shape_xyz": [int(value) for value in check.shape],
        "spacing_xyz_mm": [float(value) for value in check.header.get_zooms()[:3]],
        "raw_min_max": [int(raw.min()), int(raw.max())],
        "hu_min_max": [int(hu_xyz.min()), int(hu_xyz.max())],
        "raw_percentiles_0p1_1_50_99_99p9": raw_percentiles.tolist(),
        "hu_percentiles_0p1_1_50_99_99p9": hu_percentiles.tolist(),
        "bytes": output_path.stat().st_size,
        "sha256": sha256(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {
        "dataset": "DIR-Lab COPDgene COPD1-COPD10",
        "raw_dtype": "little-endian signed int16",
        "raw_storage_order": "ZYX",
        "nifti_storage_order": "XYZ",
        "rescale_intercept_hu": RESCALE_INTERCEPT,
        "cases": {},
    }
    for case, metadata in CASE_METADATA.items():
        shape_xyz = metadata["shape_xyz"]
        spacing_xyz = metadata["spacing_xyz"]
        raw_case = args.raw_root / f"copd{case}"
        case_report: dict[str, object] = {
            "shape_xyz": list(shape_xyz),
            "spacing_xyz_mm": list(spacing_xyz),
            "phases": {},
            "landmarks": {},
        }
        for phase, breath_hold in PHASES.items():
            raw_path = raw_case / f"copd{case}_{breath_hold}CT.img"
            output_path = args.output_root / f"COPD_{case:04d}_{phase}.nii.gz"
            case_report["phases"][phase] = convert_phase(
                raw_path, output_path, shape_xyz, spacing_xyz
            )
            landmark_path = raw_case / f"copd{case}_300_{breath_hold}_xyz_r1.txt"
            case_report["landmarks"][phase] = load_landmarks(landmark_path, shape_xyz)
        report["cases"][f"COPD_{case:04d}"] = case_report
        print(
            json.dumps(
                {
                    "case": case,
                    "shape_xyz": shape_xyz,
                    "spacing_xyz_mm": spacing_xyz,
                    "status": "converted_and_validated",
                },
                sort_keys=True,
            ),
            flush=True,
        )

    report_path = args.output_root / "conversion_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report={report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
