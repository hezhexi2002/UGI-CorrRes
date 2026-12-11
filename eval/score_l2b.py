#!/usr/bin/env python3
"""Learn2Breath public PSMAReg proxy scorer.

The lobe Dice path matches the private validation scorer, but the folding term
below does not.  Use ``score_l2b_official_exact.py`` for validation decisions;
it reproduces the private centered-difference, fixed-lobe-mask folding value.

官方 scorer（基于 PSMAReg scoring.py + Codabench Dataset 页约定）硬事实:
  - DVF 文件名 NLST_XXXX_DVF.nii.gz，定义在 INSP 网格，EXP->INSP（warp EXP moving -> INSP fixed）。
  - channel-first [3,X,Y,Z]（shape[0]!=3 时自动 permute(3,0,1,2)）。
  - scorer 对提交 DVF F.interpolate(scale_factor=2, trilinear, align_corners=False) 上采样到全分辨率再 warp。
    => 提交件是半分辨率 (3,112,96,112)，pixdim = INSP spacing x 2。
  - SpatialTransformer(size=(224,192,224), mode='nearest')，new_locs = identity_grid + flow，3D channel 反转 [2,1,0] 送 grid_sample(align_corners=False)。
  - lobe Dice: 对每个 lobe label 求 Dice 后取均值; L2B lobe label = [8,16,32,64,128]。
  - public-proxy folding: trans = pred_disp(full) + get_identity_grid; mask = INSP_CT[1:-1,1:-1,1:-1] > 0; percent_ndv = non_diff_volume / total_voxels * 100。

本脚本逐 case 输出 mean_lobe_dsc / folding_percent / composite，并在末尾给均值。
Composite formula: mean_dsc - folding_percent / 100.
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

# bundled digital_diffeomorphism + surface_distance 必须取自 PSMAReg scorer 目录，
# 不是 pip 的 digital-diffeomorphism（API 不同）。
DEFAULT_SCORER_DIR = Path("~/l2b/Learn2Reg26_PSMA/psmareg_scoring_program").expanduser()

LOBE_LABELS = [8, 16, 32, 64, 128]
FULL_SIZE = (224, 192, 224)  # (H, W, D) — INSP 全分辨率
UPSAMPLE_FACTOR = 2  # scorer 固定 x2 trilinear 上采样


class SpatialTransformer(torch.nn.Module):
    """与官方 scorer 完全一致的 N-D SpatialTransformer (VoxMorph)."""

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
    from surface_distance import metrics as surface_metrics
    scores = {}
    for lid in label_ids:
        d = surface_metrics.compute_dice_coefficient(
            fixed_lobe == lid, warped_moving_lobe == lid)
        if not np.isnan(d):
            scores[str(lid)] = float(d)
    return scores


def compute_mean_lobe_dice(fixed_lobe: np.ndarray, warped_moving_lobe: np.ndarray,
                           label_ids=LOBE_LABELS) -> float:
    scores = compute_lobe_dice_scores(fixed_lobe, warped_moving_lobe, label_ids)
    if not scores:
        return float("nan")
    return float(np.mean(list(scores.values())))


def load_disp(path: Path, device: torch.device, target_size=FULL_SIZE) -> torch.Tensor:
    """加载 DVF -> [1,3,X,Y,Z];自动 channel-first;必要时 trilinear 上采到全分辨率(值已是全分辨voxel量纲则上采值不变).
    若提交件已是全分辨率则跳过上采."""
    arr = nib.load(str(path)).get_fdata()
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(device)
    if t.shape[0] != 3:
        t = t.permute(3, 0, 1, 2).contiguous()
    else:
        t = t.clone()
    t = t.unsqueeze(0)
    cur = t.shape[2:]
    if cur != target_size:
        # 半分辨率(或其他):上采到全分辨率;displacement 值已对应全分辨率voxel量纲时直接插值即可
        # 若是 PSMAReg 惯例(scale_factor=2 上采且不调值),这里也等价
        f = tuple(tgt / c for tgt, c in zip(target_size, cur))
        # 比例须一致才 scale_factor; 否则用 size=
        if len(set(f)) == 1:
            with torch.inference_mode():
                t = F.interpolate(t, scale_factor=f[0], mode="trilinear", align_corners=False)
        else:
            with torch.inference_mode():
                t = F.interpolate(t, size=target_size, mode="trilinear", align_corners=False)
        # 若半分辨率数组值是半分辨率voxel量纲,需按上采比例放大位移值(保持物理意义)
        # PSMAReg scorer F.interpolate(scale_factor=2)不放大值 -> 提交值已是fullresvox量纲.
        # 这里只需补全采样点,不改语义,但若 DVF 是半分辨率vox量纲则需乘比例.
        # 本项目 baseline --full-res 已经在半分辨率补到全分辨率且值是fullres量纲,故无需再调.
    return t  # [1,3,224,192,224]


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

    # folding — 在全分辨率上算
    disp_np = disp.squeeze(0).cpu().numpy()  # [3,224,192,224]
    trans = disp_np + dd.get_identity_grid(disp_np)
    jac_dets = dd.calc_jac_dets(trans)
    mask = insp_ct[1:-1, 1:-1, 1:-1] > 0
    _, _, non_diff_volume, _ = dd.calc_measurements(jac_dets, mask)
    total_voxels = float(np.sum(mask))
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
    ap.add_argument("--pred-dir", required=True, help="目录含 NLST_XXXX_DVF.nii.gz")
    ap.add_argument("--val-root", default="~/l2b/data/Learn2Breath_train_val_data/validation",
                    help="validation 根目录（含 ct_data/ seg_net/）")
    ap.add_argument("--scorer-dir", default=str(DEFAULT_SCORER_DIR),
                    help="psmareg_scoring_program 目录（含 digital_diffeomorphism.py + surface_distance/）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default=None,
                    help="Optional path for exact per-case and aggregate metrics")
    args = ap.parse_args()

    sys.path.insert(0, args.scorer_dir)
    import digital_diffeomorphism as dd

    device = torch.device(args.device)
    spatial_trans = SpatialTransformer(size=FULL_SIZE, mode="nearest").to(device)
    spatial_trans.eval()

    val_root = Path(args.val_root).expanduser()
    ct_dir, seg_dir, subjects = case_subjects(val_root)
    if args.subjects:
        want = set(args.subjects)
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
                "folding_implementation": "public PSMAReg proxy; validate final value on Codabench",
                "cases": rows,
                "mean_dsc": float(md),
                "folding_percent": float(mf),
                "composite": float(mc),
                "n": len(rows),
            }, indent=2, sort_keys=True))
    else:
        print("No subjects scored.")


if __name__ == "__main__":
    main()
