#!/usr/bin/env python3
"""Merge four cache shards and build controlled COPD oversampling views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def safe_link(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() and destination.resolve() == source.resolve():
        return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.symlink_to(source.absolute())


def merge_cache(project: Path) -> list[Path]:
    output = project / "pair_cache_base" / "cases"
    paths = []
    for shard in sorted((project / "pair_cache_shards").glob("shard_*")):
        for source in sorted((shard / "cases").glob("NLST_*.npz")):
            safe_link(source, output / source.name)
            paths.append(output / source.name)
    if len(paths) != 208 or len({path.name for path in paths}) != 208:
        raise RuntimeError(f"Expected 208 unique cached pairs, found {len(paths)}")
    manifest = {
        "number_of_subjects": len(paths),
        "subjects": [path.stem.split("_")[1] for path in sorted(paths)],
        "contains_labels": False,
    }
    (output.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return sorted(paths)


def build_view(project: Path, copies: int, base_paths: list[Path]) -> None:
    name = {1: "once", 4: "x4", 8: "x8"}[copies]
    cache_cases = project / "datasets" / name / "cache" / "cases"
    teacher_view = project / "datasets" / name / "teacher"
    teacher_base = project / "teacher_full208"
    entries = []
    for source in base_paths:
        subject = source.stem.split("_")[1]
        safe_link(source, cache_cases / source.name)
        teacher = teacher_base / f"NLST_{subject}_corrfield_anchors.npz"
        safe_link(teacher, teacher_view / teacher.name)
        entries.append(subject)
        if not subject.startswith("9"):
            continue
        case = int(subject[-2:])
        for copy_index in range(1, copies):
            alias = f"{copy_index}{case:03d}"
            safe_link(source, cache_cases / f"NLST_{alias}.npz")
            safe_link(
                teacher,
                teacher_view / f"NLST_{alias}_corrfield_anchors.npz",
            )
            entries.append(alias)
    report = {
        "copd_copies": copies,
        "number_of_pairs": len(entries),
        "number_of_copd_entries": 8 * copies,
        "contains_labels": False,
    }
    (cache_cases.parent / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    base_paths = merge_cache(args.project)
    if args.merge_only:
        print(json.dumps({"merged": len(base_paths)}))
        return 0
    for copies in (1, 4, 8):
        build_view(args.project, copies, base_paths)
    print(json.dumps({"merged": len(base_paths), "views": ["once", "x4", "x8"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
