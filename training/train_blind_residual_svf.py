#!/usr/bin/env python3
"""Train a label-free respiratory residual SVF after frozen UniGradICON."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import time

from icon_registration.losses import MINDSSC
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from residual_svf_utils import (
    build_model,
    compose,
    exp_velocity,
    global_ncc_loss,
    gradient_loss,
    hessian_structure,
    jacobian_determinant,
    masked_mse,
    model_input,
    soft_dice_loss,
    warp,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--teacher-dir")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--val-count", type=int, default=8)
    parser.add_argument(
        "--val-subject-list",
        help="Optional newline-delimited validation subjects; overrides random val-count split",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--channels", nargs="+", type=int, default=(16, 32, 64, 96))
    parser.add_argument("--max-velocity", type=float, default=4.0)
    parser.add_argument("--ss-steps", type=int, default=6)
    parser.add_argument("--mind-weight", type=float, default=1.0)
    parser.add_argument("--ncc-weight", type=float, default=0.10)
    parser.add_argument("--structure-weight", type=float, default=0.10)
    parser.add_argument("--lung-weight", type=float, default=0.05)
    parser.add_argument("--smooth-weight", type=float, default=0.01)
    parser.add_argument("--jac-weight", type=float, default=0.5)
    parser.add_argument("--jac-min", type=float, default=0.02)
    parser.add_argument("--velocity-weight", type=float, default=0.001)
    parser.add_argument("--inverse-weight", type=float, default=0.10)
    parser.add_argument("--anchor-weight", type=float, default=0.0)
    parser.add_argument("--anchor-beta", type=float, default=0.75)
    parser.add_argument("--synthetic-weight", type=float, default=0.25)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--validate-every", type=int, default=25)
    parser.add_argument("--validation-max-cases", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


class CachedPairs(Dataset):
    def __init__(self, paths: list[Path], teacher_dir: Path | None = None):
        self.paths = paths
        self.teacher_dir = teacher_dir

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with np.load(path) as archive:
            output = {
                key: torch.from_numpy(archive[key].astype(np.float32))
                for key in archive.files
            }
        subject = path.stem.split("_")[1]
        if self.teacher_dir is not None:
            teacher_path = self.teacher_dir / f"NLST_{subject}_corrfield_anchors.npz"
            with np.load(teacher_path) as archive:
                output.update(
                    {
                        f"teacher_{key}": torch.from_numpy(
                            archive[key].astype(np.float32)
                        )
                        for key in archive.files
                        if key.startswith(("fixed_", "residual_", "weight_"))
                    }
                )
        output["subject"] = subject
        return output


def teacher_anchor_loss(residual, batch, beta, device):
    from residual_svf_utils import sample_points

    if residual.shape[0] != 2:
        raise ValueError("CorrField teacher training currently requires batch-size=1")
    losses = []
    for index, suffix in enumerate(("ab", "ba")):
        points = batch[f"teacher_fixed_{suffix}_xyz"][0].to(device)
        targets = batch[f"teacher_residual_{suffix}_xyz"][0].to(device)
        weights = batch[f"teacher_weight_{suffix}"][0].to(device)
        predicted = sample_points(residual[index : index + 1], points)
        per_anchor = F.smooth_l1_loss(
            predicted, targets, beta=beta, reduction="none"
        ).mean(1)
        losses.append((per_anchor * weights).sum() / (weights.sum() + 1e-6))
    return torch.stack(losses).mean()


def split_paths(
    cache_dir: Path,
    val_count: int,
    seed: int,
    val_subject_list: str | None = None,
):
    paths = sorted((cache_dir / "cases").glob("NLST_*.npz"))
    if val_subject_list:
        wanted = {
            line.strip()
            for line in Path(val_subject_list).read_text().splitlines()
            if line.strip()
        }
        by_subject = {path.stem.split("_")[1]: path for path in paths}
        missing = wanted - set(by_subject)
        if missing:
            raise ValueError(f"Unknown validation subjects: {sorted(missing)}")
        val_paths = sorted(by_subject[subject] for subject in wanted)
        val_set = set(val_paths)
        train_paths = sorted(path for path in paths if path not in val_set)
        if not train_paths or not val_paths:
            raise ValueError("Explicit split must leave non-empty train and validation sets")
    else:
        if val_count <= 0 or val_count >= len(paths):
            raise ValueError("val-count must be positive and smaller than the cache")
        rng = random.Random(seed)
        rng.shuffle(paths)
        train_paths, val_paths = sorted(paths[val_count:]), sorted(paths[:val_count])

    # The x4/x8 views contain multiple names pointing to the same COPD pair.
    train_sources = {p.resolve(strict=True) for p in train_paths}
    val_sources = {p.resolve(strict=True) for p in val_paths}
    if train_sources & val_sources:
        raise ValueError(
            "Train and validation contain aliases of the same pair. "
            "Use --val-subject-list with official_val40.txt for oversampled views."
        )
    return train_paths, val_paths


def real_loss(model, batch, args, mind_metric, device):
    fixed = batch["fixed"].to(device)
    moving = batch["moving"].to(device)
    fixed_mask = batch["fixed_mask"].to(device)
    moving_mask = batch["moving_mask"].to(device)
    initial_ab = batch["initial_ab"].to(device)
    initial_ba = batch["initial_ba"].to(device)

    fixed_both = torch.cat((fixed, moving), dim=0)
    moving_both = torch.cat((moving, fixed), dim=0)
    fixed_mask_both = torch.cat((fixed_mask, moving_mask), dim=0)
    moving_mask_both = torch.cat((moving_mask, fixed_mask), dim=0)
    initial_both = torch.cat((initial_ab, initial_ba), dim=0)

    raw_velocity = model(
        model_input(
            fixed_both,
            moving_both,
            fixed_mask_both,
            moving_mask_both,
            initial_both,
        )
    )
    velocity = args.max_velocity * torch.tanh(raw_velocity)
    residual = exp_velocity(velocity, args.ss_steps)
    total = compose(initial_both, residual)
    warped_moving = warp(moving_both, total, padding="border")
    warped_mask = warp(moving_mask_both, total, padding="zeros")

    with torch.no_grad():
        fixed_mind = mind_metric.compute_mindssc(fixed_both)
        moving_mind = mind_metric.compute_mindssc(moving_both)
        fixed_structure = hessian_structure(fixed_both)
        moving_structure = hessian_structure(moving_both)
    warped_mind = warp(moving_mind, total, padding="border")
    warped_structure = warp(moving_structure, total, padding="border")
    mind = masked_mse(fixed_mind, warped_mind, fixed_mask_both)
    ncc = global_ncc_loss(fixed_both, warped_moving, fixed_mask_both)
    structure = masked_mse(fixed_structure, warped_structure, fixed_mask_both)
    lung = soft_dice_loss(fixed_mask_both, warped_mask)
    smooth = gradient_loss(velocity)
    jacobian = jacobian_determinant(total)
    jac = F.relu(args.jac_min - jacobian).square().mean()
    velocity_penalty = velocity.square().mean()

    batch_size = fixed.shape[0]
    total_ab, total_ba = total[:batch_size], total[batch_size:]
    inverse_ab = compose(total_ab, total_ba)
    inverse_ba = compose(total_ba, total_ab)
    inverse = 0.5 * (inverse_ab.square().mean() + inverse_ba.square().mean())
    anchor = torch.zeros((), device=device)
    anchor_weight = float(getattr(args, "anchor_weight", 0.0))
    if anchor_weight > 0.0:
        anchor = teacher_anchor_loss(
            residual, batch, float(args.anchor_beta), device
        )
    loss = (
        args.mind_weight * mind
        + args.ncc_weight * ncc
        + args.structure_weight * structure
        + args.lung_weight * lung
        + args.smooth_weight * smooth
        + args.jac_weight * jac
        + args.velocity_weight * velocity_penalty
        + args.inverse_weight * inverse
        + anchor_weight * anchor
    )
    metrics = {
        "real_loss": float(loss.detach()),
        "mind": float(mind.detach()),
        "ncc": float(ncc.detach()),
        "structure": float(structure.detach()),
        "lung": float(lung.detach()),
        "smooth": float(smooth.detach()),
        "jac": float(jac.detach()),
        "inverse": float(inverse.detach()),
        "anchor": float(anchor.detach()),
        "velocity_rms": float(torch.sqrt(velocity_penalty.detach())),
        "fold_fraction": float((jacobian <= 0.0).float().mean().detach()),
    }
    return loss, metrics, fixed, fixed_mask


def synthetic_velocity(mask: torch.Tensor, maximum: float) -> torch.Tensor:
    batch, _, sx, sy, sz = mask.shape
    smooth_mask = F.avg_pool3d(mask, kernel_size=9, stride=1, padding=4)
    control = torch.randn((batch, 3, 7, 6, 7), device=mask.device) * 0.35
    random_field = F.interpolate(control, size=(sx, sy, sz), mode="trilinear", align_corners=True)
    x = torch.linspace(-1.0, 1.0, sx, device=mask.device).view(1, 1, sx, 1, 1)
    y = torch.linspace(-1.0, 1.0, sy, device=mask.device).view(1, 1, 1, sy, 1)
    z = torch.linspace(-1.0, 1.0, sz, device=mask.device).view(1, 1, 1, 1, sz)
    expansion = 0.7 + 0.8 * torch.rand((batch, 1, 1, 1, 1), device=mask.device)
    diaphragm = 1.5 + 1.5 * torch.rand((batch, 1, 1, 1, 1), device=mask.device)
    sign = torch.where(
        torch.rand((batch, 1, 1, 1, 1), device=mask.device) > 0.5,
        1.0,
        -1.0,
    )
    analytic = torch.cat(
        (
            expansion * x.expand(batch, -1, -1, sy, sz),
            0.7 * expansion * y.expand(batch, -1, sx, -1, sz),
            sign * diaphragm * ((1.0 - z) * 0.5).expand(batch, -1, sx, sy, -1),
        ),
        dim=1,
    )
    velocity = (analytic + random_field) * smooth_mask
    rms = torch.sqrt(velocity.square().sum(dim=1, keepdim=True).mean(dim=(2, 3, 4), keepdim=True))
    scale = torch.clamp(maximum / (3.0 * rms + 1e-6), max=1.0)
    return velocity * scale


def synthetic_loss(model, fixed, fixed_mask, args, mind_metric):
    target_velocity = synthetic_velocity(fixed_mask, args.max_velocity)
    inverse_residual = exp_velocity(-target_velocity, args.ss_steps)
    moving = warp(fixed, inverse_residual, padding="border")
    moving_mask = warp(fixed_mask, inverse_residual, padding="zeros")
    initial = torch.zeros(
        (fixed.shape[0], 3, *fixed.shape[2:]), device=fixed.device, dtype=fixed.dtype
    )
    predicted = args.max_velocity * torch.tanh(
        model(model_input(fixed, moving, fixed_mask, moving_mask, initial))
    )
    weights = F.avg_pool3d(fixed_mask, kernel_size=7, stride=1, padding=3)
    epe = (((predicted - target_velocity).square().sum(dim=1, keepdim=True) + 1e-6).sqrt() * weights).sum() / (
        weights.sum() + 1e-6
    )
    predicted_residual = exp_velocity(predicted, args.ss_steps)
    warped = warp(moving, predicted_residual, padding="border")
    with torch.no_grad():
        fixed_mind = mind_metric.compute_mindssc(fixed)
        moving_mind = mind_metric.compute_mindssc(moving)
    image = masked_mse(
        fixed_mind,
        warp(moving_mind, predicted_residual, padding="border"),
        fixed_mask,
    )
    ncc = global_ncc_loss(fixed, warped, fixed_mask)
    loss = epe + 0.25 * image + 0.05 * ncc
    return loss, {
        "synthetic_loss": float(loss.detach()),
        "synthetic_epe": float(epe.detach()),
        "synthetic_mind": float(image.detach()),
        "synthetic_ncc": float(ncc.detach()),
        "synthetic_target_rms": float(torch.sqrt(target_velocity.square().mean()).detach()),
    }


@torch.inference_mode()
def validate(model, loader, args, mind_metric, device, max_cases: int):
    model.eval()
    rows = []
    for index, batch in enumerate(loader):
        if max_cases > 0 and index >= max_cases:
            break
        _, metrics, _, _ = real_loss(model, batch, args, mind_metric, device)
        rows.append(metrics)
    model.train()
    return {
        key: sum(row[key] for row in rows) / len(rows)
        for key in rows[0]
    } | {"n": len(rows)}


def save_checkpoint(path, model, optimizer, step, args, train_paths, val_paths):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": step,
            "config": vars(args),
            "train_subjects": [path.stem.split("_")[1] for path in train_paths],
            "val_subjects": [path.stem.split("_")[1] for path in val_paths],
        },
        str(path),
    )


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    cache_dir = Path(args.cache_dir).expanduser()
    teacher_dir = Path(args.teacher_dir).expanduser() if args.teacher_dir else None
    output = Path(args.output_dir).expanduser()
    checkpoints = output / "checkpoints"
    if args.anchor_weight > 0 and teacher_dir is None:
        raise ValueError("Positive --anchor-weight requires --teacher-dir")
    train_paths, val_paths = split_paths(
        cache_dir, args.val_count, args.seed, args.val_subject_list
    )
    if teacher_dir is not None:
        missing = [
            path.stem.split("_")[1]
            for path in train_paths + val_paths
            if not (teacher_dir / f"{path.stem}_corrfield_anchors.npz").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing CorrField teachers: {missing[:10]}")
        if args.batch_size != 1:
            raise ValueError("CorrField teacher training requires --batch-size 1")
    checkpoints.mkdir(parents=True, exist_ok=False)
    (output / "split.json").write_text(
        json.dumps(
            {
                "train": [path.stem.split("_")[1] for path in train_paths],
                "val": [path.stem.split("_")[1] for path in val_paths],
            },
            indent=2,
            sort_keys=True,
        )
    )
    (output / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True))
    train_loader = DataLoader(
        CachedPairs(train_paths, teacher_dir),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        CachedPairs(val_paths, teacher_dir), batch_size=1, num_workers=0
    )
    model = build_model(args.channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    mind_metric = MINDSSC(radius=1, dilation=2)
    iterator = iter(train_loader)
    log = (output / "train.jsonl").open("w")
    started = time.time()

    for step in range(1, args.max_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        real, real_metrics, fixed, fixed_mask = real_loss(
            model, batch, args, mind_metric, device
        )
        synthetic, synthetic_metrics = synthetic_loss(
            model, fixed, fixed_mask, args, mind_metric
        )
        loss = real + args.synthetic_weight * synthetic
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        row = {
            "global_step": step,
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "elapsed_seconds": time.time() - started,
        } | real_metrics | synthetic_metrics
        log.write(json.dumps(row, sort_keys=True) + "\n")
        log.flush()
        if step == 1 or step % 5 == 0:
            print(json.dumps(row, sort_keys=True), flush=True)

        if args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
            save_checkpoint(
                checkpoints / f"step_{step:06d}.trch",
                model,
                optimizer,
                step,
                args,
                train_paths,
                val_paths,
            )
        if args.validate_every > 0 and step % args.validate_every == 0:
            validation = {
                "global_step": step,
                "validation": validate(
                    model,
                    val_loader,
                    args,
                    mind_metric,
                    device,
                    args.validation_max_cases,
                ),
            }
            log.write(json.dumps(validation, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(validation, sort_keys=True), flush=True)

    save_checkpoint(
        output / "final.trch",
        model,
        optimizer,
        args.max_steps,
        args,
        train_paths,
        val_paths,
    )
    log.close()


if __name__ == "__main__":
    main()
