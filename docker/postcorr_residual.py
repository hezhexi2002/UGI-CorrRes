#!/usr/bin/env python3
"""Minimal inference helpers for the locked post-CorrField residual SVF."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


def resize_tensor(tensor: torch.Tensor, size, mode: str = "trilinear") -> torch.Tensor:
    kwargs = {"size": tuple(int(value) for value in size), "mode": mode}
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


def compose(first: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Compose pull fields as phi_first(phi_residual(x))."""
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


def normalize_ct(array: np.ndarray) -> np.ndarray:
    return np.clip((array.astype(np.float32) + 1000.0) / 2000.0, 0.0, 1.0)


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


def array_to_low_tensor(
    array: np.ndarray,
    size,
    mode: str = "trilinear",
) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(array))[None, None].float()
    return resize_tensor(tensor, size, mode=mode)


def load_field(path: Path) -> np.ndarray:
    array = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if array.shape[0] == 3:
        return array
    if array.shape[-1] == 3:
        return np.moveaxis(array, -1, 0)
    raise ValueError(f"Expected a three-component field, got {array.shape}")


def build_model(channels=(16, 32, 64, 96)):
    vendor = Path(__file__).resolve().parent / "vendor"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
    from monai.networks.nets import UNet

    return UNet(
        spatial_dims=3,
        in_channels=6,
        out_channels=3,
        channels=tuple(int(value) for value in channels),
        strides=(2,) * (len(channels) - 1),
        num_res_units=2,
        norm="INSTANCE",
    )


def warp(
    source: torch.Tensor,
    flow: torch.Tensor,
    padding: str = "border",
) -> torch.Tensor:
    return F.grid_sample(
        source,
        make_grid(flow),
        mode="bilinear",
        padding_mode=padding,
        align_corners=False,
    )


def model_input(
    fixed: torch.Tensor,
    moving: torch.Tensor,
    fixed_mask: torch.Tensor,
    moving_mask: torch.Tensor,
    initial: torch.Tensor,
) -> torch.Tensor:
    warped_moving = warp(moving, initial, padding="border")
    warped_mask = warp(moving_mask, initial, padding="zeros")
    magnitude = torch.sqrt(initial.square().sum(dim=1, keepdim=True) + 1e-6)
    magnitude = torch.log1p(magnitude) / np.log(31.0)
    return torch.cat(
        (
            fixed,
            warped_moving,
            fixed - warped_moving,
            fixed_mask,
            warped_mask,
            magnitude.clamp(0.0, 1.0),
        ),
        dim=1,
    )


def load_model(path: Path, device: torch.device):
    payload = torch.load(str(path), map_location=device, weights_only=False)
    config = payload["config"]
    model = build_model(config["channels"]).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, {
        "global_step": int(payload["global_step"]),
        "max_velocity": float(config["max_velocity"]),
        "ss_steps": int(config["ss_steps"]),
        "stage": str(payload.get("stage", "unknown")),
    }


def apply_postcorr_residual(
    fixed: np.ndarray,
    moving: np.ndarray,
    initial_full: torch.Tensor,
    weights: Path,
    device: torch.device,
    alpha: float,
):
    full_shape = tuple(int(value) for value in fixed.shape)
    low_shape = tuple(value // 2 for value in full_shape)
    fixed_low = array_to_low_tensor(normalize_ct(fixed), low_shape).to(device)
    moving_low = array_to_low_tensor(normalize_ct(moving), low_shape).to(device)
    fixed_mask = array_to_low_tensor(
        estimate_lung_mask(fixed).astype(np.float32), low_shape, mode="nearest"
    ).to(device)
    moving_mask = array_to_low_tensor(
        estimate_lung_mask(moving).astype(np.float32), low_shape, mode="nearest"
    ).to(device)
    initial_low = resize_tensor(initial_full, low_shape) / 2.0
    network_shape = tuple(((value + 15) // 16) * 16 for value in low_shape)
    px, py, pz = (network_shape[index] - low_shape[index] for index in range(3))
    padding = (0, pz, 0, py, 0, px)
    inputs = model_input(
        F.pad(fixed_low, padding, mode="replicate"),
        F.pad(moving_low, padding, mode="replicate"),
        F.pad(fixed_mask, padding),
        F.pad(moving_mask, padding),
        F.pad(initial_low, padding, mode="replicate"),
    )
    model, config = load_model(weights, device)
    with torch.inference_mode():
        raw = model(inputs)
        sx, sy, sz = low_shape
        velocity = config["max_velocity"] * torch.tanh(raw[..., :sx, :sy, :sz])
        residual_low = exp_velocity(velocity * alpha, config["ss_steps"])
        residual_full = resize_tensor(residual_low, full_shape) * 2.0
        total = compose(initial_full, residual_full).float()
        residual_rms = float(torch.sqrt(residual_full.square().mean()).cpu())
        residual_max = float(
            torch.linalg.vector_norm(residual_full, dim=1).max().cpu()
        )
    del model, inputs, raw, velocity, residual_low, residual_full
    torch.cuda.empty_cache()
    return total, {**config, "alpha": float(alpha), "residual_rms": residual_rms,
                   "residual_maximum": residual_max}
