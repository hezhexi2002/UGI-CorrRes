"""Small deterministic checks, no patient data, GPU or downloaded weights."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

import convert_dirlab_copd as convert
import corrfield_anchor_svf as cf
import infer_l2b_copd_fixed as fixed
import merge_and_build_views as merge
import postcorr_residual as residual
import score_dirlab_dvf_tre as tre
import score_dvf_folding_dir as folding
import score_l2b as dice
import score_l2b_official_exact as validation
import score_l2b_test_metrics as local
import setup_experiment as setup
import summarize_loo as loo
from train_blind_residual_svf import split_paths


def cli(entry, *args):
    out = io.StringIO()
    with patch.object(sys, "argv", ["test", *map(str, args)]), contextlib.redirect_stdout(out):
        entry()
    return out.getvalue()


def save(path, values):
    nib.save(nib.Nifti1Image(values, np.eye(4)), path)


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.native = (8, 10, 12)

    def test_dice_skips_double_absence(self):
        a = np.array([8, 8, 16, 0])
        b = np.array([8, 0, 8, 0])
        self.assertEqual(dice.compute_lobe_dice_scores(a, b), {"8": 0.5, "16": 0.0})
        with self.assertRaises(ValueError):
            dice.compute_lobe_dice_scores(a * 0, b * 0)

    def test_displacement_layout_and_voxel_units(self):
        path = self.root / "field.nii.gz"
        for shape in ((3, *self.native), (*self.native, 3), (3, 4, 5, 6)):
            save(path, np.full(shape, 2, np.float32))
            result = dice.load_disp(path, torch.device("cpu"), self.native)
            self.assertEqual(tuple(result.shape), (1, 3, *self.native))
            self.assertTrue(torch.allclose(result, torch.full_like(result, 2)))

    def test_reject_malformed_or_nonfinite_fields(self):
        path = self.root / "field.nii.gz"
        for shape, value in (((3, *self.native), np.nan), ((3, *self.native), np.inf),
                             ((2, *self.native), 0), (self.native, 0)):
            save(path, np.full(shape, value, np.float32))
            with self.assertRaises(ValueError):
                dice.load_disp(path, torch.device("cpu"), self.native)
            with self.assertRaises(ValueError):
                tre.load_field(path)
            with self.assertRaises(ValueError):
                folding.folding(path, 2)

    def test_centered_jacobian(self):
        field = np.zeros((3, *self.native), np.float32)
        mask = np.ones(self.native, np.uint8)
        for slope, expected in ((0, 0), (-1, 100), (-2, 100)):
            field[0] = slope * np.arange(self.native[0])[:, None, None]
            save(self.root / "field.nii.gz", field)
            self.assertEqual(validation.exact_folding_percent(field, mask), expected)
            self.assertEqual(folding.folding(self.root / "field.nii.gz", 3)["fold_percent"], expected)
        with self.assertRaises(ValueError):
            validation.exact_folding_percent(field, mask * 0)

    def test_local_nlst_cli_on_small_lattice(self):
        seg = self.root / "seg_net"
        ct = self.root / "ct_data"
        seg.mkdir()
        ct.mkdir()
        labels = np.zeros(self.native, np.uint8)
        for i, lid in enumerate(dice.LOBE_LABELS):
            labels[i+1, 2:8, 2:10] = lid
        fissure = np.zeros_like(labels)
        fissure[3, 3:6, 4:8] = 1
        for phase in ("INSP", "EXP"):
            save(ct / f"NLST_0001_{phase}.nii.gz", labels)
            save(seg / f"NLST_0001_{phase}_lobe.nii.gz", labels)
            save(seg / f"NLST_0001_{phase}_fissure.nii.gz", fissure)
        save(self.root / "NLST_0001_DVF.nii.gz", np.zeros((3, *self.native), np.float32))
        dest = self.root / "metrics.json"
        args = ("--pred-dir", self.root, "--val-root", self.root,
                "--device", "cpu", "--subjects", "0001", "--json-out", dest)
        for mod in (validation, local):
            with patch.object(mod, "FULL_SIZE", self.native), patch.object(
                mod, "load_disp", lambda path, device: dice.load_disp(path, device, self.native)
            ):
                cli(mod.main, *args)
            data = json.loads(dest.read_text())
            if mod is validation:
                self.assertEqual(data["mean_dsc"], 1)
                self.assertEqual(data["folding_percent"], 0)
            else:
                self.assertEqual(data["mean"]["lobe_dsc"], 1)
                self.assertEqual(data["mean"]["costophrenic_asd_mm"], 0)
                self.assertEqual(data["mean"]["fissure_hd95_mm"], 0)

    def test_dirlab_raw_orientation_hu_and_one_based_bounds(self):
        raw = np.arange(24, dtype="<i2").reshape(2, 3, 4)
        src = self.root / "case.img"
        dst = self.root / "case.nii.gz"
        raw.tofile(src)
        convert.convert_phase(src, dst, (4, 3, 2), (1, 1, 2.5))
        np.testing.assert_array_equal(nib.load(dst).get_fdata(), raw.transpose(2, 1, 0) - 1024)
        pts = self.root / "coords.txt"
        np.savetxt(pts, np.tile([4, 3, 2], (300, 1)))
        self.assertEqual(convert.load_landmarks(pts, (4, 3, 2))["count"], 300)
        np.savetxt(pts, np.tile([0, 1, 1], (300, 1)))
        with self.assertRaises(RuntimeError):
            convert.load_landmarks(pts, (4, 3, 2))

    def test_dirlab_subject_and_landmark_sd(self):
        for case in (1, 2):
            save(self.root / f"COPD_{case:04d}_INSP.nii.gz", np.zeros(self.native))
            field = np.zeros((3, *self.native), np.float32)
            field[0] = np.arange(self.native[0])[:, None, None]
            save(self.root / f"NLST_{9000 + case}_DVF.nii.gz", field)
            raw = self.root / f"copd{case}"
            raw.mkdir()
            pts = np.tile([case, 1, 1], (300, 1))
            pts[150:, 0] += 2
            for phase in ("iBH", "eBH"):
                np.savetxt(raw / f"copd{case}_300_{phase}_xyz_r1.txt", pts)
        dest = self.root / "tre.json"
        cli(tre.main, "--pred-dir", self.root, "--copd-root", self.root,
            "--raw-root", self.root, "--cases", 1, 2, "--json-out", dest)
        data = json.loads(dest.read_text())
        self.assertEqual(data["subject_summary"]["mean"], 1.5)
        self.assertEqual(data["subject_summary"]["std"], 0.5)
        self.assertGreater(data["aggregate"]["std"], data["subject_summary"]["std"])

    def test_split_and_symlinks(self):
        # Exercise relative paths even if the test directory is outside the repo.
        project = Path(os.path.relpath(self.root)) / "work"
        nlst, copd = project.parent / "nlst", project.parent / "copd"
        for root, prefix, ids in ((nlst, "NLST", range(11, 211)), (copd, "COPD", range(1, 11))):
            root.mkdir()
            for n in ids:
                for phase in ("INSP", "EXP"):
                    (root / f"{prefix}_{n:04d}_{phase}.nii.gz").touch()
        cli(setup.main, "--official-root", nlst, "--copd-root", copd, "--project", project)
        shards = project / "subject_lists"
        self.assertTrue((project / "training_view/NLST_9001_EXP.nii.gz").is_file())
        ts = project / "teacher_full208"
        ts.mkdir()
        for i in range(1, 5):
            cases = project / f"pair_cache_shards/shard_{i}/cases"
            cases.mkdir(parents=True)
            ids = (shards / f"cache_shard_{i}.txt").read_text().splitlines()
            self.assertEqual(len(ids), 52)
            for subject in ids:
                (cases / f"NLST_{subject}.npz").touch()
                (ts / f"NLST_{subject}_corrfield_anchors.npz").touch()
        cli(merge.main, "--project", project, "--merge-only")
        cli(merge.main, "--project", project)
        view = project / "datasets/x8/cache"
        train, val = split_paths(view, 40, 2026, str(shards / "official_val40.txt"))
        self.assertEqual((len(train), len(val)), (224, 40))
        self.assertEqual(len({p.resolve() for p in train}), 168)
        self.assertTrue(all(p.is_file() for p in train + val))
        self.assertTrue((view.parent / "teacher/NLST_1001_corrfield_anchors.npz").is_file())
        bad = self.root / "leaking.txt"
        bad.write_text("1001\n")
        with self.assertRaisesRegex(ValueError, "aliases"):
            split_paths(view, 40, 2026, str(bad))

    def test_loo_summarizes_fixed_comparison(self):
        def record(ids):
            baseline = {str(n): float(n) for n in ids}
            return {
                "baseline": {"case_tre_mm": baseline},
                "ranked": [
                    {"alpha": 0.75, "checkpoint": "step_000025", "case_tre_mm": baseline},
                    {"alpha": 0.5, "checkpoint": "step_000025",
                     "case_tre_mm": {str(n): float(n)-0.5 for n in ids}},
                ],
            }
        for held in range(1, 9):
            fold = self.root / str(held)
            fold.mkdir()
            config = {"cases": [n for n in range(1, 9) if n != held], "max_steps": 25, "seed": 2026}
            (fold / "config.json").write_text(json.dumps(config))
            (fold / "result.json").write_text(json.dumps(record([held])))
        sel = self.root / "selection.json"
        sel.write_text(json.dumps(record([9, 10])))
        out = json.loads(cli(loo.main, "--folds", self.root, "--selection", sel))
        self.assertEqual(out["landmark_loo"]["improved"], 8)
        self.assertEqual(out["selection"]["n"], 2)
        self.assertEqual(out["pooled_development"]["after_mm"], 5)
        config["cases"].append(8)
        (fold / "config.json").write_text(json.dumps(config))
        with self.assertRaises(ValueError):
            cli(loo.main, "--folds", self.root, "--selection", sel)

    def test_frozen_configuration_and_composition(self):
        args = fixed.corrfield_arguments(self.root, self.root, "cpu", (1.2,))
        self.assertEqual((args.configs, args.keypoint_spacing, args.patch_radius), (("anchor",), 3, 3))
        x = torch.linspace(0, 1, 3 * 8 * 10 * 12).reshape((1, 3, *self.native))
        for mod in (cf, residual):
            torch.testing.assert_close(mod.compose(x, torch.zeros_like(x)), x)
            torch.testing.assert_close(mod.exp_velocity(torch.zeros_like(x), 6), torch.zeros_like(x))
