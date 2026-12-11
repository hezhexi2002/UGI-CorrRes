#!/usr/bin/env python3
"""Hidden-ready CorrField anchor extraction and residual SVF refinement.

Only fixed/moving CT images and an initial pull displacement are used. CorrField
is run on the moving image after UniGradICON warping, so its correspondences are
residual pull anchors in the fixed grid. The final field is composed strictly as
``residual(x) + initial(x + residual(x))``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-root", required=True)
    parser.add_argument("--init-pred-dir", required=True)
    parser.add_argument("--corrfield-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--downsample-factor", type=int, default=2)
    parser.add_argument("--search-radius", type=int, default=5)
    parser.add_argument("--keypoint-spacing", type=int, default=4)
    parser.add_argument("--patch-radius", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=2.5)
    parser.add_argument("--beta", type=float, default=150.0)
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--foerstner-sigma", type=float, default=1.4)
    parser.add_argument("--mind-sigma", type=float, default=1.0)
    parser.add_argument("--control-size", nargs=3, type=int, default=(28, 24, 28))
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--ss-steps", type=int, default=6)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--image-weight", type=float, default=0.20)
    parser.add_argument("--boundary-weight", type=float, default=0.02)
    parser.add_argument("--costophrenic-weight", type=float, default=0.10)
    parser.add_argument("--smooth-weight", type=float, default=0.01)
    parser.add_argument("--jac-weight", type=float, default=0.5)
    parser.add_argument("--magnitude-weight", type=float, default=0.002)
    parser.add_argument("--jac-min", type=float, default=0.05)
    parser.add_argument("--distance-clip", type=float, default=8.0)
    parser.add_argument("--alphas", nargs="+", type=float, default=(0.0, 0.5, 0.75, 1.0))
    parser.add_argument("--configs", nargs="+", default=("anchor", "anchor_cp"))
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def resize_tensor(tensor: torch.Tensor, size, mode: str = "trilinear") -> torch.Tensor:
    kwargs = {"size": tuple(size), "mode": mode}
    if mode != "nearest":
        kwargs["align_corners"] = False
    return F.interpolate(tensor, **kwargs)


def make_grid(flow: torch.Tensor) -> torch.Tensor:
    _, _, sx, sy, sz = flow.shape
    x = torch.arange(sx, device=flow.device, dtype=flow.dtype).view(1, sx, 1, 1)
    y = torch.arange(sy, device=flow.device, dtype=flow.dtype).view(1, 1, sy, 1)
    z = torch.arange(sz, device=flow.device, dtype=flow.dtype).view(1, 1, 1, sz)
    gx = 2.0 * (z + flow[:, 2]) / max(sz - 1, 1) - 1.0
    gy = 2.0 * (y + flow[:, 1]) / max(sy - 1, 1) - 1.0
    gz = 2.0 * (x + flow[:, 0]) / max(sx - 1, 1) - 1.0
    return torch.stack((gx, gy, gz), dim=-1)


def warp(source: torch.Tensor, flow: torch.Tensor, mode="bilinear", padding="border"):
    return F.grid_sample(
        source,
        make_grid(flow),
        mode=mode,
        padding_mode=padding,
        align_corners=False,
    )


def compose(first: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    # Displacement fields live at voxel centres. Their composition must use a
    # true identity grid so compose(first, 0) == first. Image warping retains
    # the challenge scorer convention above, which intentionally differs.
    sampled_first = F.grid_sample(
        first,
        make_grid(residual),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return residual + sampled_first


def exp_velocity(velocity: torch.Tensor, steps: int) -> torch.Tensor:
    displacement = velocity / float(2**steps)
    for _ in range(steps):
        displacement = compose(displacement, displacement)
    return displacement


def gradient_loss(field: torch.Tensor) -> torch.Tensor:
    return sum(
        (
            (field[:, :, 1:] - field[:, :, :-1]).square().mean(),
            (field[:, :, :, 1:] - field[:, :, :, :-1]).square().mean(),
            (field[:, :, :, :, 1:] - field[:, :, :, :, :-1]).square().mean(),
        )
    ) / 3.0


def curvature_loss(field: torch.Tensor) -> torch.Tensor:
    losses = []
    for dim in (2, 3, 4):
        first = torch.diff(field, dim=dim)
        losses.append(torch.diff(first, dim=dim).square().mean())
    return sum(losses) / 3.0


def jacobian_determinant(field: torch.Tensor) -> torch.Tensor:
    base = field[:, :, :-1, :-1, :-1]
    dx = field[:, :, 1:, :-1, :-1] - base
    dy = field[:, :, :-1, 1:, :-1] - base
    dz = field[:, :, :-1, :-1, 1:] - base
    j00, j01, j02 = 1.0 + dx[:, 0], dy[:, 0], dz[:, 0]
    j10, j11, j12 = dx[:, 1], 1.0 + dy[:, 1], dz[:, 1]
    j20, j21, j22 = dx[:, 2], dy[:, 2], 1.0 + dz[:, 2]
    return (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )


def normalize_ct(array: np.ndarray) -> np.ndarray:
    return np.clip((array.astype(np.float32) + 1000.0) / 1200.0, 0.0, 1.0)


def largest_components(mask: np.ndarray, count: int = 2) -> np.ndarray:
    labels, number = ndimage.label(mask)
    if number == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = np.argsort(sizes)[-count:]
    return np.isin(labels, keep)


def estimate_lung_mask(volume_hu: np.ndarray) -> np.ndarray:
    body_seed = volume_hu > -950.0
    body = np.zeros_like(body_seed, dtype=bool)
    for index in range(body_seed.shape[2]):
        labels, number = ndimage.label(body_seed[:, :, index])
        if number == 0:
            continue
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        body[:, :, index] = ndimage.binary_fill_holes(labels == int(sizes.argmax()))
    lung = body & (volume_hu < -250.0)
    lung = largest_components(lung, count=2)
    lung = ndimage.binary_closing(lung, iterations=2)
    lung = ndimage.binary_dilation(lung, iterations=2)
    return lung.astype(np.uint8)


def load_field(path: Path) -> np.ndarray:
    array = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if array.shape[0] == 3:
        return array
    if array.shape[-1] == 3:
        return np.moveaxis(array, -1, 0)
    raise ValueError(f"Expected a three-component field, got {array.shape}")


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, iterations=1)


def costophrenic_roi(mask: np.ndarray) -> np.ndarray:
    labels, number = ndimage.label(mask)
    if number < 2:
        components = [mask]
    else:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        components = [labels == value for value in np.argsort(sizes)[-2:]]
    roi = np.zeros_like(mask, dtype=bool)
    midline = (mask.shape[0] - 1) / 2.0
    for component in components:
        points = np.argwhere(component)
        if not len(points):
            continue
        lo = points.min(0)
        hi = points.max(0)
        caudal_max = int(math.ceil(lo[2] + 0.25 * (hi[2] - lo[2] + 1)))
        width = hi[0] - lo[0] + 1
        if points[:, 0].mean() < midline:
            lateral = np.indices(mask.shape)[0] <= lo[0] + 0.40 * width
        else:
            lateral = np.indices(mask.shape)[0] >= hi[0] - 0.40 * width
        caudal = np.indices(mask.shape)[2] <= caudal_max
        roi |= ndimage.binary_dilation(component, iterations=3) & lateral & caudal
    return roi


def surface_tensors(fixed_mask: torch.Tensor, moving_mask: torch.Tensor, clip: float):
    device = fixed_mask.device
    fixed_np = fixed_mask[0, 0].detach().cpu().numpy() > 0.5
    moving_np = moving_mask[0, 0].detach().cpu().numpy() > 0.5
    fixed_boundary = binary_boundary(fixed_np)
    moving_boundary = binary_boundary(moving_np)
    fixed_distance = np.minimum(ndimage.distance_transform_edt(~fixed_boundary), clip) / clip
    moving_distance = np.minimum(ndimage.distance_transform_edt(~moving_boundary), clip) / clip
    cp_roi = costophrenic_roi(fixed_np)

    def tensor(value):
        return torch.from_numpy(value.astype(np.float32))[None, None].to(device)

    return {
        "fixed_boundary": tensor(fixed_boundary),
        "moving_boundary": tensor(moving_boundary),
        "fixed_distance": tensor(fixed_distance),
        "moving_distance": tensor(moving_distance),
        "cp_roi": tensor(cp_roi),
    }


def symmetric_surface_loss(tensors: dict, residual: torch.Tensor, roi=None):
    warped_boundary = warp(tensors["moving_boundary"], residual, padding="zeros")
    warped_distance = warp(tensors["moving_distance"], residual, padding="border")
    fixed_boundary = tensors["fixed_boundary"]
    fixed_distance = tensors["fixed_distance"]
    if roi is None:
        roi = torch.ones_like(fixed_boundary)
    moving_to_fixed = (warped_boundary * fixed_distance * roi).sum() / (
        (warped_boundary * roi).sum() + 1e-6
    )
    fixed_to_moving = (fixed_boundary * warped_distance * roi).sum() / (
        (fixed_boundary * roi).sum() + 1e-6
    )
    return 0.5 * (moving_to_fixed + fixed_to_moving)


def voxel_to_grid(points_xyz: torch.Tensor, shape) -> torch.Tensor:
    sx, sy, sz = shape
    gx = 2.0 * points_xyz[:, 2] / max(sz - 1, 1) - 1.0
    gy = 2.0 * points_xyz[:, 1] / max(sy - 1, 1) - 1.0
    gz = 2.0 * points_xyz[:, 0] / max(sx - 1, 1) - 1.0
    return torch.stack((gx, gy, gz), dim=-1).view(1, -1, 1, 1, 3)


def sample_points(volume: torch.Tensor, points_xyz: torch.Tensor) -> torch.Tensor:
    grid = voxel_to_grid(points_xyz, volume.shape[2:])
    sampled = F.grid_sample(volume, grid, align_corners=True, padding_mode="border")
    return sampled[0, :, :, 0, 0].transpose(0, 1)


def import_corrfield(path: Path):
    sys.path.insert(0, str(path))
    from belief_propagation import tbp
    from foerstner import foerstner_kpts
    from graphs import kpts_dist, minimum_spanning_tree
    from mindssc import mindssc
    from similarity import ssd
    from utils import flow_world, get_disp, kpts_world

    return {
        "tbp": tbp,
        "foerstner_kpts": foerstner_kpts,
        "kpts_dist": kpts_dist,
        "minimum_spanning_tree": minimum_spanning_tree,
        "mindssc": mindssc,
        "ssd": ssd,
        "flow_world": flow_world,
        "get_disp": get_disp,
        "kpts_world": kpts_world,
    }


def compute_marginals(modules, keypoints, image, fixed_features, moving_features, args):
    cost = args.alpha * modules["ssd"](
        keypoints,
        fixed_features,
        moving_features,
        args.search_radius,
        1,
        args.patch_radius,
    )
    count = int(keypoints.shape[1])
    if count < 8:
        raise RuntimeError(f"Only {count} CorrField keypoints were extracted")
    last_error = None
    for neighbours in (64, 48, 32, 16, 8):
        neighbours = min(neighbours, count - 1)
        try:
            distance = modules["kpts_dist"](
                keypoints, image, args.beta, neighbours
            )
            edges, level = modules["minimum_spanning_tree"](distance)
            marginals = modules["tbp"](cost, edges, level, distance)
            return marginals, cost, neighbours
        except Exception as error:
            last_error = error
    raise RuntimeError("Could not build a connected CorrField graph") from last_error


def probabilities_and_flow(modules, marginals, displacement, gamma, shape):
    flat = marginals.view(1, marginals.shape[1], -1)
    probabilities = F.softmax(-gamma * flat, dim=2)
    flow_normalized = (
        probabilities.unsqueeze(-1) * displacement.view(1, 1, -1, 3)
    ).sum(2)
    flow_voxel = modules["flow_world"](
        flow_normalized, shape, align_corners=True
    )
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(2)
    entropy = entropy / math.log(probabilities.shape[2])
    return probabilities, flow_normalized, flow_voxel, entropy


@torch.inference_mode()
def extract_anchors(modules, fixed, moving_initialized, mask, args):
    shape = tuple(int(value) for value in fixed.shape[2:])
    fixed_features = modules["mindssc"](fixed, 1, args.mind_sigma)
    moving_features = modules["mindssc"](moving_initialized, 1, args.mind_sigma)
    keypoints = modules["foerstner_kpts"](
        fixed, mask, args.foerstner_sigma, args.keypoint_spacing
    )
    marginal_forward, _, neighbours = compute_marginals(
        modules, keypoints, fixed, fixed_features, moving_features, args
    )
    displacement = modules["get_disp"](
        1, args.search_radius, shape, device=fixed.device
    )
    _, flow_forward_normalized, flow_forward_voxel, _ = probabilities_and_flow(
        modules, marginal_forward, displacement, args.gamma, shape
    )
    moving_keypoints = keypoints + flow_forward_normalized
    marginal_backward, _, _ = compute_marginals(
        modules, moving_keypoints, fixed, moving_features, fixed_features, args
    )
    _, _, flow_backward_voxel, _ = probabilities_and_flow(
        modules, marginal_backward, displacement, args.gamma, shape
    )
    symmetric = 0.5 * (
        marginal_forward.view(1, keypoints.shape[1], -1)
        + marginal_backward.view(1, keypoints.shape[1], -1).flip(2)
    )
    probabilities, _, residual_voxel, entropy = probabilities_and_flow(
        modules, symmetric, displacement, args.gamma, shape
    )
    fixed_voxel = modules["kpts_world"](keypoints, shape, align_corners=True)[0]
    moving_voxel = fixed_voxel + residual_voxel[0]
    cycle = torch.linalg.vector_norm(
        flow_forward_voxel[0] + flow_backward_voxel[0], dim=1
    )
    fixed_descriptor = sample_points(fixed_features, fixed_voxel)
    initial_descriptor = sample_points(moving_features, fixed_voxel)
    matched_descriptor = sample_points(moving_features, moving_voxel)
    initial_error = (fixed_descriptor - initial_descriptor).square().mean(1)
    matched_error = (fixed_descriptor - matched_descriptor).square().mean(1)
    improvement = initial_error - matched_error
    raw_confidence = (1.0 - entropy[0]).clamp_min(0.0) * torch.exp(-cycle / 2.0)
    scale = improvement.abs().median().clamp_min(1e-4)
    raw_confidence *= 0.5 + 0.5 * torch.sigmoid(improvement / scale)
    low = torch.quantile(raw_confidence, 0.20)
    high = torch.quantile(raw_confidence, 0.80)
    confidence = 0.2 + 0.8 * ((raw_confidence - low) / (high - low + 1e-6)).clamp(0, 1)
    residual_norm = torch.linalg.vector_norm(residual_voxel[0], dim=1)
    valid = (
        torch.isfinite(confidence)
        & torch.isfinite(residual_norm)
        & (residual_norm <= args.search_radius * math.sqrt(3.0) + 0.1)
    )
    if int(valid.sum()) < 64:
        raise RuntimeError(f"Only {int(valid.sum())} valid CorrField anchors remain")
    return {
        "fixed_features": fixed_features,
        "moving_features": moving_features,
        "fixed": fixed_voxel[valid],
        "moving": moving_voxel[valid],
        "residual": residual_voxel[0][valid],
        "weight": confidence[valid],
        "entropy": entropy[0][valid],
        "cycle": cycle[valid],
        "initial_error": initial_error[valid],
        "matched_error": matched_error[valid],
        "neighbours": neighbours,
        "total_extracted": int(keypoints.shape[1]),
    }


def sparse_anchor_loss(residual, points, targets, weights):
    predicted = sample_points(residual, points)
    per_anchor = F.smooth_l1_loss(predicted, targets, beta=0.75, reduction="none").mean(1)
    return (per_anchor * weights).sum() / (weights.sum() + 1e-6)


def mind_loss(fixed_features, moving_features, residual, mask):
    warped_features = warp(moving_features, residual, padding="border")
    weight = mask.expand_as(fixed_features)
    return ((fixed_features - warped_features).square() * weight).sum() / (
        weight.sum() + 1e-6
    )


def alpha_name(alpha: float) -> str:
    return f"alpha_{alpha:.2f}".replace(".", "p")


def save_field(path: Path, field: torch.Tensor, reference: nib.Nifti1Image):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    array = field[0].detach().cpu().numpy().astype(np.float32)
    temporary = path.with_name(f".{path.name}.tmp.nii.gz")
    try:
        nib.save(nib.Nifti1Image(array, reference.affine, header), str(temporary))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def optimize_configuration(
    name,
    anchors,
    initial_low,
    initial_full,
    fixed_mask,
    moving_mask_initialized,
    surface,
    full_shape,
    fixed_image,
    destination,
    args,
):
    device = initial_low.device
    control = torch.zeros((1, 3, *args.control_size), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([control], lr=args.lr)
    cp_weight = args.costophrenic_weight if name == "anchor_cp" else 0.0
    best = None
    started = time.time()
    for iteration in range(1, args.iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        velocity = resize_tensor(control, initial_low.shape[2:])
        residual = exp_velocity(velocity, args.ss_steps)
        total = compose(initial_low, residual)
        anchor_loss = sparse_anchor_loss(
            residual, anchors["fixed"], anchors["residual"], anchors["weight"]
        )
        image_loss = mind_loss(
            anchors["fixed_features"], anchors["moving_features"], residual, fixed_mask
        )
        boundary_loss = symmetric_surface_loss(surface, residual)
        cp_loss = symmetric_surface_loss(surface, residual, surface["cp_roi"])
        smooth_loss = 0.5 * (gradient_loss(velocity) + curvature_loss(velocity))
        jacobian = jacobian_determinant(total)
        jac_loss = F.relu(args.jac_min - jacobian).square().mean()
        magnitude_loss = velocity.square().mean()
        loss = (
            args.anchor_weight * anchor_loss
            + args.image_weight * image_loss
            + args.boundary_weight * boundary_loss
            + cp_weight * cp_loss
            + args.smooth_weight * smooth_loss
            + args.jac_weight * jac_loss
            + args.magnitude_weight * magnitude_loss
        )
        loss.backward()
        optimizer.step()
        record = {
            "iteration": iteration,
            "loss": float(loss.detach()),
            "anchor": float(anchor_loss.detach()),
            "mind": float(image_loss.detach()),
            "boundary": float(boundary_loss.detach()),
            "costophrenic": float(cp_loss.detach()),
            "smooth": float(smooth_loss.detach()),
            "jacobian": float(jac_loss.detach()),
            "fold_fraction": float((jacobian <= 0).float().mean()),
        }
        if best is None or record["loss"] < best["record"]["loss"]:
            best = {"control": control.detach().clone(), "record": record}
        if iteration == 1 or iteration % 20 == 0 or iteration == args.iterations:
            print(f"{name} {json.dumps(record, sort_keys=True)}", flush=True)

    with torch.inference_mode():
        velocity = resize_tensor(best["control"], initial_low.shape[2:])
        rows = []
        for alpha in args.alphas:
            residual_low = exp_velocity(velocity * alpha, args.ss_steps)
            residual_full = resize_tensor(residual_low, full_shape) * args.downsample_factor
            total_full = compose(initial_full, residual_full)
            jacobian = jacobian_determinant(total_full)
            path = destination / name / alpha_name(alpha) / f"NLST_{args.subject}_DVF.nii.gz"
            save_field(path, total_full, fixed_image)
            point_error = torch.linalg.vector_norm(
                sample_points(residual_low, anchors["fixed"]) - anchors["residual"], dim=1
            )
            rows.append(
                {
                    "alpha": alpha,
                    "path": str(path),
                    "anchor_error_mean": float((point_error * anchors["weight"]).sum() / anchors["weight"].sum()),
                    "anchor_error_p95": float(torch.quantile(point_error, 0.95)),
                    "fold_fraction": float((jacobian <= 0).float().mean()),
                    "jac_min": float(jacobian.min()),
                }
            )
    return {
        "configuration": name,
        "elapsed_seconds": time.time() - started,
        "best_iteration": best["record"],
        "candidates": rows,
    }


def process_case(subject, modules, args, device):
    args.subject = subject
    started = time.time()
    val_root = Path(args.val_root).expanduser()
    ct_root = val_root / "ct_data"
    fixed_image = nib.load(str(ct_root / f"NLST_{subject}_INSP.nii.gz"))
    fixed_np = np.asarray(fixed_image.dataobj, dtype=np.float32)
    moving_np = np.asarray(
        nib.load(str(ct_root / f"NLST_{subject}_EXP.nii.gz")).dataobj,
        dtype=np.float32,
    )
    full_shape = tuple(int(value) for value in fixed_np.shape)
    low_shape = tuple(value // args.downsample_factor for value in full_shape)

    def low_tensor(array, mode="trilinear"):
        source = torch.from_numpy(np.ascontiguousarray(array))[None, None].float()
        return resize_tensor(source, low_shape, mode=mode).to(device)

    fixed = low_tensor(normalize_ct(fixed_np))
    moving = low_tensor(normalize_ct(moving_np))
    fixed_mask_np = estimate_lung_mask(fixed_np)
    moving_mask_np = estimate_lung_mask(moving_np)
    fixed_mask = low_tensor(fixed_mask_np.astype(np.float32), mode="nearest")
    moving_mask = low_tensor(moving_mask_np.astype(np.float32), mode="nearest")
    initial_full = torch.from_numpy(
        load_field(Path(args.init_pred_dir).expanduser() / f"NLST_{subject}_DVF.nii.gz")
    )[None].to(device)
    initial_low = resize_tensor(initial_full, low_shape) / args.downsample_factor
    moving_initialized = warp(moving, initial_low, padding="border")
    moving_mask_initialized = warp(moving_mask, initial_low, padding="zeros")
    corrfield_mask = (fixed_mask > 0.5).float()
    anchors = extract_anchors(
        modules, fixed, moving_initialized, corrfield_mask, args
    )
    # CorrField extraction runs under inference_mode. Clone its tensor outputs
    # outside that context so autograd may save them while optimizing the SVF.
    anchors = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in anchors.items()
    }

    case_root = Path(args.output_dir).expanduser() / subject
    case_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        case_root / "corrfield_residual_anchors.npz",
        fixed_xyz=anchors["fixed"].cpu().numpy().astype(np.float32),
        moving_xyz=anchors["moving"].cpu().numpy().astype(np.float32),
        residual_xyz=anchors["residual"].cpu().numpy().astype(np.float32),
        weight=anchors["weight"].cpu().numpy().astype(np.float32),
        entropy=anchors["entropy"].cpu().numpy().astype(np.float32),
        cycle=anchors["cycle"].cpu().numpy().astype(np.float32),
        initial_mind_error=anchors["initial_error"].cpu().numpy().astype(np.float32),
        matched_mind_error=anchors["matched_error"].cpu().numpy().astype(np.float32),
    )
    anchor_report = {
        "subject": subject,
        "total_extracted": anchors["total_extracted"],
        "retained": int(anchors["fixed"].shape[0]),
        "graph_neighbours": anchors["neighbours"],
        "residual_mean": float(torch.linalg.vector_norm(anchors["residual"], dim=1).mean()),
        "residual_p95": float(torch.quantile(torch.linalg.vector_norm(anchors["residual"], dim=1), 0.95)),
        "cycle_mean": float(anchors["cycle"].mean()),
        "entropy_mean": float(anchors["entropy"].mean()),
        "initial_mind_error": float(anchors["initial_error"].mean()),
        "matched_mind_error": float(anchors["matched_error"].mean()),
        "matched_improvement": float((anchors["initial_error"] - anchors["matched_error"]).mean()),
    }
    print(f"anchors {json.dumps(anchor_report, sort_keys=True)}", flush=True)

    surface = surface_tensors(
        fixed_mask, (moving_mask_initialized > 0.5).float(), args.distance_clip
    )
    configurations = []
    for name in args.configs:
        configurations.append(
            optimize_configuration(
                name,
                anchors,
                initial_low,
                initial_full,
                fixed_mask,
                moving_mask_initialized,
                surface,
                full_shape,
                fixed_image,
                case_root,
                args,
            )
        )
    report = {
        "subject": subject,
        "elapsed_seconds": time.time() - started,
        "anchor_report": anchor_report,
        "configurations": configurations,
        "arguments": vars(args) | {"subject": subject},
    }
    (case_root / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"completed {subject} elapsed={report['elapsed_seconds']:.2f}s", flush=True)
    return report


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    modules = import_corrfield(Path(args.corrfield_dir).expanduser())
    output = Path(args.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True))
    reports = []
    for subject in args.subjects:
        reports.append(process_case(subject, modules, args, device))
        torch.cuda.empty_cache()
    (output / f"summary_{'_'.join(args.subjects)}.json").write_text(
        json.dumps(reports, indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    main()
