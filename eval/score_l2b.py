#!/usr/bin/env python3
"""Historical PSMAReg proxy and shared NLST validation helpers.

Use score_l2b_official_exact.py for our reconstruction of the validation scores.
This legacy CLI needs the separate PSMAReg digital_diffeomorphism helper.
Neither script evaluates the private COPDGene test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib

LOBE_LABELS = [8, 16, 32, 64, 128]
FULL_SIZE = (224, 192, 224)  # INSP lattice in (X, Y, Z) order


class SpatialTransformer(torch.nn.Module):
    """Warp moving labels using the convention used for validation."""

    def __init__(self, size, mode="bilinear"):
        super().__init__()
        self.mode = mode
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(*vectors, indexing="ij")
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)
        self.register_buffer("grid", grid)

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
        if len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]
        elif len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        return F.grid_sample(src, new_locs, align_corners=False, mode=self.mode)


def compute_lobe_dice_scores(fixed_lobe: np.ndarray, warped_moving_lobe: np.ndarray,
                             label_ids=LOBE_LABELS) -> dict[str, float]:
    if fixed_lobe.shape != warped_moving_lobe.shape:
        raise ValueError("Lobe maps must be on the same grid")
    if not (np.isfinite(fixed_lobe).all() and np.isfinite(warped_moving_lobe).all()):
        raise ValueError("Lobe maps must be finite")
    scores = {}
    for lid in label_ids:
        a, b = fixed_lobe == lid, warped_moving_lobe == lid
        denominator = np.count_nonzero(a) + np.count_nonzero(b)
        if denominator:  # Skip a label absent on both sides, as in surface_distance.
            scores[str(lid)] = 2.0 * np.count_nonzero(a & b) / denominator
    if not scores:
        raise ValueError("No requested lobe labels found in either volume")
    return scores


def compute_mean_lobe_dice(fixed_lobe: np.ndarray, warped_moving_lobe: np.ndarray,
                           label_ids=LOBE_LABELS) -> float:
    scores = compute_lobe_dice_scores(fixed_lobe, warped_moving_lobe, label_ids)
    return float(np.mean(list(scores.values())))


def load_disp(path: Path, device: torch.device, target_size=FULL_SIZE) -> torch.Tensor:
    """Read [3,X,Y,Z] or [X,Y,Z,3] in full-grid voxel units.

    Legacy inputs on a half-sized lattice still store full-grid displacements.
    Interpolation changes only their sampling density.
    """
    arr = nib.load(str(path)).get_fdata(dtype=np.float32)
    target = tuple(target_size)
    allowed = {target, tuple(n // 2 for n in target)}
    if arr.ndim == 4 and arr.shape[0] == 3 and arr.shape[1:] in allowed:
        pass
    elif arr.ndim == 4 and arr.shape[-1] == 3 and arr.shape[:-1] in allowed:
        arr = np.moveaxis(arr, -1, 0)
    else:
        raise ValueError(f"Unexpected displacement shape {arr.shape} for {path}")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite displacement in {path}")
    field = torch.from_numpy(np.ascontiguousarray(arr))[None].to(device)
    if tuple(field.shape[2:]) != target:
        field = F.interpolate(field, size=target, mode="trilinear", align_corners=False)
    return field


def case_subjects(val_root: Path, limit=None):
    ct_dir = val_root / "ct_data"
    seg_dir = val_root / "seg_net"
    subjects = sorted(p.name.split("_")[1] for p in ct_dir.glob("NLST_*_INSP.nii.gz"))
    if limit:
        subjects = subjects[:limit]
    return ct_dir, seg_dir, subjects


def score_case(subject: str, pred_dir: Path, ct_dir: Path, seg_dir: Path,
               spatial_trans: SpatialTransformer, device: torch.device, dd) -> dict:
    pred_path = pred_dir / f"NLST_{subject}_DVF.nii.gz"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing DVF: {pred_path}")
    disp = load_disp(pred_path, device)  # [1,3,224,192,224]

    insp_lobe = nib.load(str(seg_dir / f"NLST_{subject}_INSP_lobe.nii.gz")).get_fdata().astype(np.float32)
    exp_lobe = nib.load(str(seg_dir / f"NLST_{subject}_EXP_lobe.nii.gz")).get_fdata().astype(np.float32)
    insp_ct = nib.load(str(ct_dir / f"NLST_{subject}_INSP.nii.gz")).get_fdata().astype(np.float32)

    # warp EXP(moving) lobe -> INSP(fixed) space
    mv = torch.from_numpy(exp_lobe).to(device).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        warped = spatial_trans(mv, disp).squeeze(0).squeeze(0)
    warped_lobe = torch.round(warped).cpu().numpy()
    lobe_dice = compute_lobe_dice_scores(insp_lobe, warped_lobe)
    mean_dsc = float(np.mean(list(lobe_dice.values())))

    # Legacy folding is evaluated on the full lattice.
    disp_np = disp.squeeze(0).cpu().numpy()  # [3,224,192,224]
    trans = disp_np + dd.get_identity_grid(disp_np)
    jac_dets = dd.calc_jac_dets(trans)
    mask = insp_ct[1:-1, 1:-1, 1:-1] > 0
    _, _, non_diff_volume, _ = dd.calc_measurements(jac_dets, mask)
    total_voxels = float(np.sum(mask))
    if not total_voxels:
        raise ValueError("Empty proxy mask")
    folding = non_diff_volume / total_voxels * 100.0

    composite = mean_dsc - folding / 100.0
    return {
        "subject": subject,
        "mean_dsc": mean_dsc,
        "lobe_dice": lobe_dice,
        "folding_percent": folding,
        "composite": composite,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True, help="Directory containing NLST_XXXX_DVF.nii.gz")
    ap.add_argument("--val-root", required=True, help="Validation root with ct_data/ and seg_net/")
    ap.add_argument("--scorer-dir", required=True, help="PSMAReg directory with digital_diffeomorphism.py")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default=None,
                    help="Optional path for per-case and aggregate proxy metrics")
    args = ap.parse_args()

    scorer_dir = Path(args.scorer_dir).expanduser().resolve()
    if not (scorer_dir / "digital_diffeomorphism.py").is_file():
        ap.error("Legacy folding requires digital_diffeomorphism.py. For validation use score_l2b_official_exact.py.")
    sys.path.insert(0, str(scorer_dir))
    import digital_diffeomorphism as dd

    device = torch.device(args.device)
    spatial_trans = SpatialTransformer(size=FULL_SIZE, mode="nearest").to(device)
    spatial_trans.eval()

    val_root = Path(args.val_root).expanduser()
    ct_dir, seg_dir, subjects = case_subjects(val_root)
    if args.subjects:
        want = set(args.subjects)
        if want - set(subjects):
            ap.error(f"Unknown subjects: {sorted(want - set(subjects))}")
        subjects = [s for s in subjects if s in want]
    if args.limit:
        subjects = subjects[: args.limit]

    pred_dir = Path(args.pred_dir).expanduser()
    rows = []
    for s in subjects:
        r = score_case(s, pred_dir, ct_dir, seg_dir, spatial_trans, device, dd)
        rows.append(r)
        print(f"NLST_{s}  DSC={r['mean_dsc']:.4f}  fold={r['folding_percent']:.4f}%  comp={r['composite']:.4f}")

    if rows:
        md = np.mean([r["mean_dsc"] for r in rows])
        mf = np.mean([r["folding_percent"] for r in rows])
        mc = np.mean([r["composite"] for r in rows])
        print("-" * 60)
        print(f"MEAN  DSC={md:.4f}  fold={mf:.4f}%  comp={mc:.4f}  (N={len(rows)})")
        if args.json_out:
            output = Path(args.json_out).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({
                "formula": "mean_dsc - folding_percent / 100",
                "folding_implementation": "historical PSMAReg proxy, positive-CT mask",
                "cases": rows,
                "mean_dsc": float(md),
                "folding_percent": float(mf),
                "composite": float(mc),
                "n": len(rows),
            }, indent=2, sort_keys=True))
    else:
        ap.error("No subjects scored. Check --val-root and --subjects.")


if __name__ == "__main__":
    main()
