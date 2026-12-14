"""Summarize the locked eight landmark fits separately from cases 9 and 10."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev


def read_scores(path, case_ids):
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = {str(case) for case in case_ids}
    # Take the prespecified pair from the grid even if retraining changed its rank.
    matches = [
        row for row in data["ranked"]
        if row["checkpoint"] == "step_000025" and row["alpha"] == 0.5
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one result at update 25 and scale 0.50 in {path}")
    before = data["baseline"]["case_tre_mm"]
    after = matches[0]["case_tre_mm"]
    if set(before) != expected or set(after) != expected:
        raise ValueError(f"Case IDs do not match expected subjects in {path}")
    if any(not math.isfinite(v) or v < 0 for x in (before, after) for v in x.values()):
        raise ValueError(f"Invalid TRE in {path}")
    return [(before[str(case)], after[str(case)]) for case in case_ids]


def summarize(pairs):
    before, after = zip(*pairs)
    return {
        "n": len(pairs),
        "before_mm": mean(before),
        "after_mm": mean(after),
        "before_subject_sd_mm": pstdev(before),
        "after_subject_sd_mm": pstdev(after),
        "improved": sum(b < a for a, b in pairs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    loo = []
    for case in range(1, 9):
        folder = args.folds / str(case)
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        train = [n for n in range(1, 9) if n != case]
        if (sorted(cfg["cases"]) != train or cfg["max_steps"] != 25
                or cfg["seed"] != 2026):
            raise ValueError(f"Unexpected training configuration in {folder}")
        loo.extend(read_scores(folder / "result.json", [case]))
    selection = read_scores(args.selection, [9, 10])
    print(json.dumps({
        "landmark_loo": summarize(loo),
        "selection": summarize(selection),
        "pooled_development": summarize(loo + selection),
    }, indent=2))


if __name__ == "__main__":
    main()
