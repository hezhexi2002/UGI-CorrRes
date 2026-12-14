#!/usr/bin/env python3
"""Create read-only training views and deterministic subject lists."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def link(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.symlink_to(source.absolute())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", required=True, type=Path)
    parser.add_argument("--copd-root", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    args = parser.parse_args()

    view = args.project / "training_view"
    official_ids = sorted(
        path.name.split("_")[1]
        for path in args.official_root.glob("NLST_*_INSP.nii.gz")
    )
    if len(official_ids) != 200:
        raise RuntimeError(f"Expected 200 official pairs, found {len(official_ids)}")
    for subject in official_ids:
        for phase in ("INSP", "EXP"):
            name = f"NLST_{subject}_{phase}.nii.gz"
            link(args.official_root / name, view / name)

    copd_train_ids = []
    for case in range(1, 9):
        subject = f"9{case:03d}"
        copd_train_ids.append(subject)
        for phase in ("INSP", "EXP"):
            link(
                args.copd_root / f"COPD_{case:04d}_{phase}.nii.gz",
                view / f"NLST_{subject}_{phase}.nii.gz",
            )

    copd_val_root = args.project / "copd_holdout_view" / "ct_data"
    for case in (9, 10):
        subject = f"9{case:03d}"
        for phase in ("INSP", "EXP"):
            link(
                args.copd_root / f"COPD_{case:04d}_{phase}.nii.gz",
                copd_val_root / f"NLST_{subject}_{phase}.nii.gz",
            )

    all_ids = sorted(official_ids + copd_train_ids)
    lists = args.project / "subject_lists"
    lists.mkdir(parents=True, exist_ok=True)
    for index in range(4):
        shard = all_ids[index::4]
        (lists / f"cache_shard_{index + 1}.txt").write_text(
            "\n".join(shard) + "\n", encoding="utf-8"
        )

    shuffled = list(official_ids)
    random.Random(2026).shuffle(shuffled)
    official_val = sorted(shuffled[:40])
    (lists / "official_val40.txt").write_text(
        "\n".join(official_val) + "\n", encoding="utf-8"
    )
    payload = {
        "official_pairs": len(official_ids),
        "copd_train_pairs": len(copd_train_ids),
        "copd_holdout_cases": [9, 10],
        "cache_shard_sizes": [len(all_ids[index::4]) for index in range(4)],
        "official_val_subjects": official_val,
        "contains_labels": False,
    }
    (args.project / "setup.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
