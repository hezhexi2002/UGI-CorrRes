#!/usr/bin/env python3
"""Conservative UniGradICON domain adaptation with official and DIR-Lab COPD pairs."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", required=True)
    parser.add_argument("--copd-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--initial-weights", required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--official-steps-per-copd", type=int, default=1)
    parser.add_argument("--official-val-count", type=int, default=20)
    parser.add_argument("--copd-val-cases", nargs="*", type=int, default=(9, 10))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--desired-shape", nargs=3, type=int, default=(175, 175, 175))
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke-data-only", action="store_true")
    return parser.parse_args()


def load_resized(path: Path, size: tuple[int, int, int]) -> torch.Tensor:
    array_xyz = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    if array_xyz.ndim != 3:
        raise ValueError(f"Expected 3D CT, got {array_xyz.shape}: {path}")
    array_zyx = np.ascontiguousarray(array_xyz.transpose(2, 1, 0))
    tensor = torch.from_numpy(array_zyx)[None, None]
    tensor = F.interpolate(tensor, size=size, mode="trilinear", align_corners=False)
    return tensor.squeeze(0).clamp(-1000.0, 1000.0).add(1000.0).div(2000.0)


def paired_flips(moving: torch.Tensor, fixed: torch.Tensor):
    for axis in (1, 2, 3):
        if torch.rand(()) < 0.5:
            moving = torch.flip(moving, (axis,))
            fixed = torch.flip(fixed, (axis,))
    return moving, fixed


class PairedCTDataset(Dataset):
    def __init__(self, pairs, desired_shape, augment: bool, domain: str):
        self.pairs = list(pairs)
        self.desired_shape = tuple(desired_shape)
        self.augment = augment
        self.domain = domain

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        case_id, moving_path, fixed_path = self.pairs[index]
        moving = load_resized(moving_path, self.desired_shape)
        fixed = load_resized(fixed_path, self.desired_shape)
        if self.augment:
            moving, fixed = paired_flips(moving, fixed)
        return moving, fixed, case_id


def official_pairs(root: Path):
    ids = sorted(path.name.split("_")[1] for path in root.glob("NLST_*_INSP.nii.gz"))
    return [
        (
            f"NLST_{case_id}",
            root / f"NLST_{case_id}_EXP.nii.gz",
            root / f"NLST_{case_id}_INSP.nii.gz",
        )
        for case_id in ids
    ]


def copd_pairs(root: Path):
    pairs = []
    for case in range(1, 11):
        moving = root / f"COPD_{case:04d}_EXP.nii.gz"
        fixed = root / f"COPD_{case:04d}_INSP.nii.gz"
        if not moving.is_file() or not fixed.is_file():
            raise FileNotFoundError(f"Missing COPD pair {case}: {moving}, {fixed}")
        pairs.append((f"COPD_{case:04d}", moving, fixed))
    return pairs


def split_official(pairs, val_count: int, seed: int):
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    if val_count <= 0 or val_count >= len(shuffled):
        raise ValueError("official-val-count must be between 1 and dataset size - 1")
    return sorted(shuffled[val_count:]), sorted(shuffled[:val_count])


def split_copd(pairs, val_cases):
    wanted = {f"COPD_{case:04d}" for case in val_cases}
    unknown = wanted - {pair[0] for pair in pairs}
    if unknown:
        raise ValueError(f"Unknown COPD validation cases: {sorted(unknown)}")
    train = [pair for pair in pairs if pair[0] not in wanted]
    val = [pair for pair in pairs if pair[0] in wanted]
    if not train:
        raise ValueError("At least one COPD case must remain for training")
    return train, val


def make_loader(dataset, batch_size, shuffle, workers, seed):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def next_batch(loader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def load_model(weights: Path, device: torch.device):
    import unigradicon

    model = unigradicon.get_unigradicon().to(device)
    state = torch.load(str(weights), map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    return model


def save_checkpoint(path: Path, model, step: int, args):
    torch.save(
        {"state_dict": model.state_dict(), "global_step": step, "config": vars(args)},
        str(path),
    )


@torch.inference_mode()
def validate(model, loader, device):
    if loader is None:
        return None
    model.eval()
    rows = []
    for moving, fixed, case_ids in loader:
        result = model(moving.to(device), fixed.to(device))
        rows.append({"case_id": case_ids[0], "icon_loss": float(result.all_loss)})
    model.train()
    return {
        "mean_icon_loss": float(np.mean([row["icon_loss"] for row in rows])),
        "n": len(rows),
        "cases": rows,
    }


def summarize_tensor(name: str, tensor: torch.Tensor) -> dict[str, object]:
    return {
        "name": name,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": float(tensor.min()),
        "max": float(tensor.max()),
        "mean": float(tensor.mean()),
        "finite": bool(torch.isfinite(tensor).all()),
    }


def main() -> int:
    args = parse_args()
    if args.official_steps_per_copd < 0:
        raise ValueError("official-steps-per-copd must be non-negative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    desired_shape = tuple(args.desired_shape)
    official_train_pairs, official_val_pairs = split_official(
        official_pairs(Path(args.official_root)), args.official_val_count, args.seed
    )
    copd_train_pairs, copd_val_pairs = split_copd(
        copd_pairs(Path(args.copd_root)), args.copd_val_cases
    )
    official_train = PairedCTDataset(official_train_pairs, desired_shape, True, "official")
    official_val = PairedCTDataset(official_val_pairs, desired_shape, False, "official")
    copd_train = PairedCTDataset(copd_train_pairs, desired_shape, True, "copd")
    copd_val = PairedCTDataset(copd_val_pairs, desired_shape, False, "copd")
    summary = {
        "official_train": len(official_train),
        "official_val": len(official_val),
        "copd_train": len(copd_train),
        "copd_val": len(copd_val),
        "copd_val_cases": list(args.copd_val_cases),
        "desired_shape_zyx": list(desired_shape),
    }

    smoke = {}
    for name, dataset in (("official", official_train), ("copd", copd_train)):
        moving, fixed, case_id = dataset[0]
        smoke[name] = {
            "case_id": case_id,
            "moving": summarize_tensor("moving", moving),
            "fixed": summarize_tensor("fixed", fixed),
        }
    print(json.dumps({"datasets": summary, "smoke": smoke}, sort_keys=True), flush=True)
    if args.smoke_data_only:
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    official_loader = make_loader(
        official_train, args.batch_size, True, args.num_workers, args.seed
    )
    copd_loader = make_loader(
        copd_train, args.batch_size, True, args.num_workers, args.seed + 1
    )
    official_val_loader = make_loader(official_val, 1, False, 0, args.seed + 2)
    copd_val_loader = (
        make_loader(copd_val, 1, False, 0, args.seed + 3) if len(copd_val) else None
    )
    device = torch.device(args.device)
    model = load_model(Path(args.initial_weights), device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    official_iter = iter(official_loader)
    copd_iter = iter(copd_loader)
    cycle = args.official_steps_per_copd + 1
    log_handle = (output_dir / "train.jsonl").open("w", encoding="utf-8")
    started = time.time()

    for step in range(1, args.max_steps + 1):
        use_copd = (step - 1) % cycle == args.official_steps_per_copd
        if use_copd:
            (moving, fixed, case_ids), copd_iter = next_batch(copd_loader, copd_iter)
            domain = "copd"
        else:
            (moving, fixed, case_ids), official_iter = next_batch(
                official_loader, official_iter
            )
            domain = "official"
        moving = moving.to(device, non_blocking=True)
        fixed = fixed.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        result = model(moving, fixed)
        loss = result.all_loss
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        if step == 1 or step % 10 == 0:
            row = {
                "global_step": step,
                "domain": domain,
                "case_id": case_ids[0],
                "loss": float(loss.detach()),
                "inverse_consistency": float(result.inverse_consistency_loss.detach()),
                "grad_norm": float(grad_norm),
                "elapsed_seconds": time.time() - started,
            }
            print(json.dumps(row, sort_keys=True), flush=True)
            log_handle.write(json.dumps(row, sort_keys=True) + "\n")
            log_handle.flush()

        if args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
            save_checkpoint(checkpoint_dir / f"step_{step:06d}.trch", model, step, args)
        if args.validate_every > 0 and step % args.validate_every == 0:
            row = {
                "global_step": step,
                "validation": {
                    "official": validate(model, official_val_loader, device),
                    "copd": validate(model, copd_val_loader, device),
                },
                "elapsed_seconds": time.time() - started,
            }
            print(json.dumps(row, sort_keys=True), flush=True)
            log_handle.write(json.dumps(row, sort_keys=True) + "\n")
            log_handle.flush()

    save_checkpoint(output_dir / "final.trch", model, args.max_steps, args)
    log_handle.close()
    print(f"output={output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
