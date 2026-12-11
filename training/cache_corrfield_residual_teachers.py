#!/usr/bin/env python3
"""Cache bidirectional CorrField sparse residual anchors from official CT pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

import corrfield_anchor_svf as corrfield


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-cache-dir", required=True)
    parser.add_argument("--corrfield-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--search-radius", type=int, default=5)
    parser.add_argument("--keypoint-spacing", type=int, default=4)
    parser.add_argument("--patch-radius", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.5)
    parser.add_argument("--beta", type=float, default=150.0)
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--foerstner-sigma", type=float, default=1.4)
    parser.add_argument("--mind-sigma", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def extract_direction(modules, fixed, moving, fixed_mask, initial, args):
    moving_initialized = corrfield.warp(moving, initial, padding="border")
    anchors = corrfield.extract_anchors(
        modules, fixed, moving_initialized, (fixed_mask > 0.5).float(), args
    )
    return {
        "fixed": anchors["fixed"].cpu().numpy().astype(np.float32),
        "residual": anchors["residual"].cpu().numpy().astype(np.float32),
        "weight": anchors["weight"].cpu().numpy().astype(np.float32),
        "entropy": anchors["entropy"].cpu().numpy().astype(np.float32),
        "cycle": anchors["cycle"].cpu().numpy().astype(np.float32),
        "initial_error": anchors["initial_error"].cpu().numpy().astype(np.float32),
        "matched_error": anchors["matched_error"].cpu().numpy().astype(np.float32),
        "neighbours": int(anchors["neighbours"]),
        "total_extracted": int(anchors["total_extracted"]),
    }


def summary(direction):
    residual_norm = np.linalg.norm(direction["residual"], axis=1)
    return {
        "retained": int(len(residual_norm)),
        "total_extracted": direction["total_extracted"],
        "graph_neighbours": direction["neighbours"],
        "residual_mean": float(residual_norm.mean()),
        "residual_p95": float(np.quantile(residual_norm, 0.95)),
        "entropy_mean": float(direction["entropy"].mean()),
        "cycle_mean": float(direction["cycle"].mean()),
        "matched_improvement": float(
            (direction["initial_error"] - direction["matched_error"]).mean()
        ),
    }


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    pair_cache = Path(args.pair_cache_dir).expanduser()
    output = Path(args.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    available = {
        path.stem.split("_")[1]: path
        for path in sorted(pair_cache.glob("NLST_*.npz"))
    }
    subjects = args.subjects or sorted(available)
    missing = sorted(set(subjects) - set(available))
    if missing:
        raise ValueError(f"Unknown cached subjects: {missing}")
    modules = corrfield.import_corrfield(Path(args.corrfield_dir).expanduser())
    corr_args = SimpleNamespace(**vars(args))
    reports = []
    started = time.time()

    for index, subject in enumerate(subjects, 1):
        destination = output / f"NLST_{subject}_corrfield_anchors.npz"
        report_path = output / f"NLST_{subject}_corrfield_report.json"
        if destination.is_file() and destination.stat().st_size > 0 and report_path.is_file():
            reports.append(json.loads(report_path.read_text()))
            print(f"[{index}/{len(subjects)}] SKIP {subject}", flush=True)
            continue
        with np.load(available[subject]) as archive:
            fixed = torch.from_numpy(archive["fixed"].astype(np.float32))[None].to(device)
            moving = torch.from_numpy(archive["moving"].astype(np.float32))[None].to(device)
            fixed_mask = torch.from_numpy(
                archive["fixed_mask"].astype(np.float32)
            )[None].to(device)
            moving_mask = torch.from_numpy(
                archive["moving_mask"].astype(np.float32)
            )[None].to(device)
            initial_ab = torch.from_numpy(
                archive["initial_ab"].astype(np.float32)
            )[None].to(device)
            initial_ba = torch.from_numpy(
                archive["initial_ba"].astype(np.float32)
            )[None].to(device)

        # Existing pair caches use [-1000, 1000] scaling. Match the validated
        # CorrField [-1000, 200] window without re-reading the raw CT volumes.
        fixed_corrfield = (fixed * (5.0 / 3.0)).clamp(0.0, 1.0)
        moving_corrfield = (moving * (5.0 / 3.0)).clamp(0.0, 1.0)
        ab = extract_direction(
            modules, fixed_corrfield, moving_corrfield, fixed_mask, initial_ab, corr_args
        )
        ba = extract_direction(
            modules, moving_corrfield, fixed_corrfield, moving_mask, initial_ba, corr_args
        )
        temporary = destination.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            fixed_ab_xyz=ab["fixed"],
            residual_ab_xyz=ab["residual"],
            weight_ab=ab["weight"],
            fixed_ba_xyz=ba["fixed"],
            residual_ba_xyz=ba["residual"],
            weight_ba=ba["weight"],
        )
        temporary.replace(destination)
        report = {
            "subject": subject,
            "ab": summary(ab),
            "ba": summary(ba),
            "elapsed_seconds": time.time() - started,
            "contains_labels": False,
        }
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
        reports.append(report)
        print(
            f"[{index}/{len(subjects)}] DONE {subject} "
            f"ab={report['ab']['retained']} ba={report['ba']['retained']} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
        torch.cuda.empty_cache()

    manifest = {
        "pair_cache_dir": str(pair_cache),
        "corrfield_dir": str(Path(args.corrfield_dir).expanduser()),
        "subjects": subjects,
        "number_of_subjects": len(subjects),
        "contains_labels": False,
        "arguments": vars(args),
    }
    suffix = f"{subjects[0]}_{subjects[-1]}_{len(subjects)}"
    (output / f"manifest_{suffix}.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    main()
