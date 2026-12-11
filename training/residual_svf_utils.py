#!/usr/bin/env python3
"""Shared geometry, losses, and model helpers for blind residual SVF training."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F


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


def warp(
    source: torch.Tensor,
    flow: torch.Tensor,
    mode: str = "bilinear",
    padding: str = "border",
) -> torch.Tensor:
    return F.grid_sample(
        source,
        make_grid(flow),
        mode=mode,
        padding_mode=padding,
        align_corners=False,
    )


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


def voxel_to_grid(points_xyz: torch.Tensor, shape) -> torch.Tensor:
    sx, sy, sz = (int(value) for value in shape)
    grid = points_xyz.clone()
    grid[:, 0] = 2.0 * grid[:, 0] / max(sx - 1, 1) - 1.0
    grid[:, 1] = 2.0 * grid[:, 1] / max(sy - 1, 1) - 1.0
    grid[:, 2] = 2.0 * grid[:, 2] / max(sz - 1, 1) - 1.0
    return grid[:, (2, 1, 0)].view(1, -1, 1, 1, 3)


def sample_points(volume: torch.Tensor, points_xyz: torch.Tensor) -> torch.Tensor:
    grid = voxel_to_grid(points_xyz, volume.shape[2:])
    sampled = F.grid_sample(
        volume,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, :, :, 0, 0].transpose(0, 1)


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


def load_native_ct(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    image = nib.load(str(path))
    return np.asarray(image.dataobj, dtype=np.float32), image


def array_to_low_tensor(array: np.ndarray, size, mode: str = "trilinear") -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(array))[None, None].float()
    return resize_tensor(tensor, size, mode=mode).squeeze(0)


def load_field(path: Path) -> np.ndarray:
    array = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if array.shape[0] == 3:
        return array
    if array.shape[-1] == 3:
        return np.moveaxis(array, -1, 0)
    raise ValueError(f"Expected a three-component field, got {array.shape}")


def normalized_map_to_low_native_xyz_dvf(
    coordinate_map: torch.Tensor,
    identity_map: torch.Tensor,
    low_xyz_shape: tuple[int, int, int],
) -> torch.Tensor:
    displacement_zyx = coordinate_map - identity_map
    low_zyx_shape = tuple(reversed(low_xyz_shape))
    displacement_zyx = F.interpolate(
        displacement_zyx,
        size=low_zyx_shape,
        mode="trilinear",
        align_corners=True,
    )
    scale = torch.tensor(
        [value - 1 for value in low_zyx_shape],
        device=displacement_zyx.device,
        dtype=displacement_zyx.dtype,
    ).view(1, 3, 1, 1, 1)
    displacement_zyx = displacement_zyx * scale
    return displacement_zyx.flip(1).permute(0, 1, 4, 3, 2)


def masked_mse(first: torch.Tensor, second: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.expand(-1, first.shape[1], -1, -1, -1)
    return ((first - second).square() * weights).sum() / (weights.sum() + 1e-6)


def global_ncc_loss(fixed: torch.Tensor, warped: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask / (mask.sum(dim=(2, 3, 4), keepdim=True) + 1e-6)
    fixed_mean = (fixed * weights).sum(dim=(2, 3, 4), keepdim=True)
    warped_mean = (warped * weights).sum(dim=(2, 3, 4), keepdim=True)
    fixed_centered = fixed - fixed_mean
    warped_centered = warped - warped_mean
    covariance = (weights * fixed_centered * warped_centered).sum(dim=(2, 3, 4))
    variance = torch.sqrt(
        (weights * fixed_centered.square()).sum(dim=(2, 3, 4))
        * (weights * warped_centered.square()).sum(dim=(2, 3, 4))
        + 1e-8
    )
    return (1.0 - covariance / variance).mean()


def soft_dice_loss(fixed: torch.Tensor, warped: torch.Tensor) -> torch.Tensor:
    dims = (2, 3, 4)
    dice = (2.0 * (fixed * warped).sum(dims) + 1e-5) / (
        fixed.sum(dims) + warped.sum(dims) + 1e-5
    )
    return 1.0 - dice.mean()


def hessian_structure(image: torch.Tensor) -> torch.Tensor:
    smooth = F.avg_pool3d(image, kernel_size=5, stride=1, padding=2)
    center = smooth[:, :, 1:-1, 1:-1, 1:-1]
    dxx = smooth[:, :, 2:, 1:-1, 1:-1] - 2 * center + smooth[:, :, :-2, 1:-1, 1:-1]
    dyy = smooth[:, :, 1:-1, 2:, 1:-1] - 2 * center + smooth[:, :, 1:-1, :-2, 1:-1]
    dzz = smooth[:, :, 1:-1, 1:-1, 2:] - 2 * center + smooth[:, :, 1:-1, 1:-1, :-2]
    dxy = 0.25 * (
        smooth[:, :, 2:, 2:, 1:-1]
        - smooth[:, :, 2:, :-2, 1:-1]
        - smooth[:, :, :-2, 2:, 1:-1]
        + smooth[:, :, :-2, :-2, 1:-1]
    )
    dxz = 0.25 * (
        smooth[:, :, 2:, 1:-1, 2:]
        - smooth[:, :, 2:, 1:-1, :-2]
        - smooth[:, :, :-2, 1:-1, 2:]
        + smooth[:, :, :-2, 1:-1, :-2]
    )
    dyz = 0.25 * (
        smooth[:, :, 1:-1, 2:, 2:]
        - smooth[:, :, 1:-1, 2:, :-2]
        - smooth[:, :, 1:-1, :-2, 2:]
        + smooth[:, :, 1:-1, :-2, :-2]
    )
    response = torch.sqrt(
        dxx.square()
        + dyy.square()
        + dzz.square()
        + 2.0 * (dxy.square() + dxz.square() + dyz.square())
        + 1e-8
    )
    response = F.pad(response, (1, 1, 1, 1, 1, 1), mode="replicate")
    scale = response.mean(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
    return torch.log1p(response / scale).clamp_max(4.0)


def build_model(channels=(16, 32, 64, 96)):
    from monai.networks.nets import UNet

    model = UNet(
        spatial_dims=3,
        in_channels=6,
        out_channels=3,
        channels=tuple(channels),
        strides=(2,) * (len(channels) - 1),
        num_res_units=2,
        norm="INSTANCE",
    )
    output_layers = []
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
            if module.out_channels == 3:
                output_layers.append(module)
    if not output_layers:
        raise RuntimeError("Could not find residual model output layer")
    for layer in output_layers:
        torch.nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            torch.nn.init.zeros_(layer.bias)
    return model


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


def save_field(path: Path, field: torch.Tensor, reference: nib.Nifti1Image):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    array = field.squeeze(0).detach().cpu().numpy().astype(np.float32)
    temporary = path.with_name(f".{path.name}.tmp.nii.gz")
    try:
        nib.save(nib.Nifti1Image(array, reference.affine, header), str(temporary))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
