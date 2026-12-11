# UGI-CorrRes: Adapting uniGradICON for Respiratory Lung CT Registration with Correspondence-Guided SVF Refinement

Official source code for **UGI-CorrRes**, our strictly image-only test-phase registration pipeline for the **MICCAI 2026 Learn2Reg Challenge (Task 2: Learn2Breath)**, published in the *Proceedings of Machine Learning Research (PMLR)*.

## Overview

**UGI-CorrRes** performs intra-patient expiratory-to-inspiratory (EXP $\rightarrow$ INSP) 3D lung CT registration using **only the two CT volumes at inference** (zero segmentation, fissure, or landmark inputs at test time) via a three-stage cascade with two stationary velocity field (SVF) refinements:

1. **Stage 1 — Unsupervised COPD-Adapted `uniGradICON` (`u_0`)**: Frozen `uniGradICON` initialized from NLST continuation (350 steps) and adapted for 400 unsupervised updates on DIR-Lab COPDGene `copd1`–`copd8` (`copd9`–`copd10` held out for selection).
2. **Stage 2 — Symmetric CorrField Sparse-Anchor SVF (`v_c`, $\alpha_c = 1.20$)**: Per-pair image-only 12-channel MIND-SSC + 3D Förstner keypoint matching inside raw-HU lung masks via symmetric MST belief propagation, fitted to a $28\times24\times28$ SVF control grid (80 Adam iterations, 6-step scaling-and-squaring).
3. **Stage 3 — Post-CorrField Learned Residual 3D U-Net (`v_θ`, $\alpha_r = 0.50$)**: Compact half-resolution ($112\times96\times112$) 6-channel MONAI 3D residual U-Net with zero-initialized output projections, pretrained from scratch using CT-only CorrField teacher anchors (`configs/stage3a_x8_aw2_syn010.json`, 800 steps) and fine-tuned on DIR-Lab `copd1`–`copd8` landmarks (`configs/stage3b_postcorr_landmark.json`, step 25 selected once on `copd9`–`copd10`).

### Official Hidden Test-Phase Results (200 COPDGene Pairs, $K=16$ Teams)

| Metric | UGI-CorrRes (`hemoyang1999`) | Notes |
|---|---:|---|
| **Overall Rank** | **4 / 16** | Final Significance Score **67.6** (95% bootstrap rank CI `4–5`) |
| **Five-Lobe DSC** | **0.910** | Lobar significance component `0.625` |
| **Fissure ASD / HD95** | **5.23 / 18.6 mm** | Fissure significance component `0.656` |
| **Mean %NDV (Folding)** | **0.0000%** | Tied lowest %NDV & tied highest Folding score (`0.813`) in the field |
| **Costophrenic ASD / HD95** | **1.18 / 6.2 mm** | Costophrenic significance component `0.625` |
| **Container Runtime (A100 40 GB)** | **47.2 ± 0.4 s / pair** | Peak VRAM `4,856 MiB`, zero threshold-adjusted folding |

---

## Repository Structure

```text
UGI-CorrRes/
├── docker/                                 # Frozen test-phase container build & standalone inference
│   ├── Dockerfile                          # CUDA 12.1.1 / PyTorch 2.3.1 / uniGradICON 1.0.4 / MONAI 1.5.1
│   ├── requirements.txt
│   ├── infer_l2b_copd_postcorr.py          # Container entrypoint (/app/infer_l2b.py)
│   ├── infer_l2b_copd_fixed.py             # Stage 1 + Stage 2 helper (exact frozen SHA-256 cf5a04bc...)
│   ├── postcorr_residual.py                # Stage 3 residual SVF inference helper
│   ├── corrfield_anchor_svf.py             # Symmetric CorrField anchor extraction & SVF fitting
│   ├── third_party/Lung250M-4B/            # Bundled Apache-2.0 PyTorch CorrField implementation
│   └── weights/                            # Checkpoint placement instructions & SHA256SUMS
├── training/                               # End-to-end Stage 1, Stage 3a, and Stage 3b training scripts
│   ├── train_copd_mixed_unigradicon.py     # Stage 1 unsupervised COPD continuation
│   ├── setup_experiment.py                 # Deterministic 160/40 NLST split + COPD train/holdout views
│   ├── cache_unigradicon_residual_training.py
│   ├── cache_corrfield_residual_teachers.py
│   ├── merge_and_build_views.py            # Builds once / x4 / x8 COPD oversampling views
│   ├── residual_svf_utils.py               # Shared geometry, SVF integration, and loss functions
│   ├── train_blind_residual_svf.py         # Stage 3a CT-only CorrField teacher pretraining
│   └── train_copd_postcorr_landmark_residual.py  # Stage 3b landmark fine-tuning
├── configs/                                # Locked hyperparameter specifications
│   ├── stage1_copd_only_s400.json
│   ├── stage3a_x8_aw2_syn010.json
│   └── stage3b_postcorr_landmark.json
└── eval/                                   # DIR-Lab TRE & Learn2Breath validation evaluation scripts
    ├── eval_copd_postcorr_landmark_checkpoints.py
    ├── score_dirlab_dvf_tre.py
    ├── score_l2b.py
    └── score_l2b_official_exact.py
```

---

## Container Build & Inference

### 1. Frozen Script Identity

All four Python files inside `docker/` match the frozen `learn2breath_copd_postcorr` submission container bit-for-bit:

| File (in `docker/`) | Container Path | SHA-256 |
|---|---|---|
| `infer_l2b_copd_postcorr.py` | `/app/infer_l2b.py` | `3e0741221d909103222395e4140b1af79e260d3a4d3bf95abd84733fa4b51eb5` |
| `infer_l2b_copd_fixed.py` | `/app/infer_l2b_copd_fixed.py` | `cf5a04bc8406c346bc57f626f6cf09ef61da312746c320ef67ab7967cfdcb5c3` |
| `postcorr_residual.py` | `/app/postcorr_residual.py` | `166dace2d2437346994c49183a2b0739060096a1b559abe49185d3fb3abeb0a4` |
| `corrfield_anchor_svf.py` | `/app/corrfield_anchor_svf.py` | `ec34db6aef1cfd4f6ec0219ed2afdd6d246366b4c8be88186e885cc118974126` |

### 2. Build & Run Offline Docker Container

Place `unigradicon_copd_step_000400.trch` and `postcorr_landmark_step_000025.trch` inside `docker/weights/` (see `docker/weights/SHA256SUMS`), then build and run offline:

```bash
docker build -t ugi-corrres:latest docker/

docker run --rm --gpus all --network none \
  -v /path/to/input:/input:ro \
  -v /path/to/output:/output \
  ugi-corrres:latest \
  /input/INSP.nii.gz /input/EXP.nii.gz /output/DVF.nii.gz
```

The output is a finite `float32` channel-first voxel displacement field of shape `(3, X, Y, Z)` aligned to the fixed INSP affine matrix.

### 3. Standalone Python Inference

```bash
python docker/infer_l2b_copd_postcorr.py \
  /path/to/INSP.nii.gz \
  /path/to/EXP.nii.gz \
  /path/to/DVF.nii.gz \
  --weights docker/weights/unigradicon_copd_step_000400.trch \
  --residual-weights docker/weights/postcorr_landmark_step_000025.trch \
  --corrfield-dir docker/third_party/Lung250M-4B/corrfield \
  --corrfield-alpha 1.20 \
  --residual-alpha 0.50 \
  --device cuda:0
```

---

## Training Pipeline

All training stages use only public datasets (**Learn2Breath NLST** and **DIR-Lab COPDGene**). Set `PYTHONPATH=training:docker` when invoking training scripts.

### Stage 1: Unsupervised COPD Continuation (`configs/stage1_copd_only_s400.json`)

```bash
python training/train_copd_mixed_unigradicon.py \
  --official-root /path/to/nlst_training \
  --copd-root /path/to/dirlab_nifti \
  --initial-weights /path/to/unigradicon_nlst_step_000350.trch \
  --output-dir runs/stage1_copd_s400 \
  --max-steps 400 --official-steps-per-copd 0 \
  --copd-val-cases 9 10 --batch-size 1 --lr 1e-6 --seed 2026
```

### Stage 3a: CT-Only CorrField Teacher Pretraining (`configs/stage3a_x8_aw2_syn010.json`)

1. Build deterministic 160/40 NLST split and COPD views via `training/setup_experiment.py`.
2. Cache bidirectional Stage 1 initializations via `training/cache_unigradicon_residual_training.py` and CT-only CorrField teacher anchors via `training/cache_corrfield_residual_teachers.py`.
3. Assemble the 8x COPD-oversampled training view (`x8`) via `training/merge_and_build_views.py`.
4. Pretrain the half-resolution residual 3D U-Net for 800 updates:

```bash
PYTHONPATH=training:docker python training/train_blind_residual_svf.py \
  --cache-dir runs/distill/datasets/x8/cache \
  --teacher-dir runs/distill/datasets/x8/teacher \
  --val-subject-list runs/distill/subject_lists/official_val40.txt \
  --output-dir runs/x8_aw2_syn010 \
  --max-steps 800 --val-count 40 --batch-size 1 --lr 1e-4 \
  --channels 16 32 64 96 --max-velocity 4.0 \
  --anchor-weight 2.0 --anchor-beta 0.75 --synthetic-weight 0.10 --seed 2026
```

### Stage 3b: Post-CorrField Landmark Fine-Tuning (`configs/stage3b_postcorr_landmark.json`)

```bash
PYTHONPATH=training:docker python training/train_copd_postcorr_landmark_residual.py \
  --cache-dir runs/distill/datasets/x8/cache \
  --direct-pred-dir runs/stage2_corrfield_alpha1p20 \
  --raw-root /path/to/dirlab_raw \
  --nifti-root /path/to/dirlab_nifti \
  --feature-checkpoint runs/x8_aw2_syn010/checkpoints/step_000800.trch \
  --output-dir runs/stage3b_postcorr_landmark \
  --cases 1 2 3 4 5 6 7 8 --max-steps 150 --lr 2e-5 \
  --max-velocity 2.0 --smooth-weight 0.05 --jac-weight 10.0 \
  --velocity-weight 0.10 --checkpoint-every 25 --seed 2026
```

Evaluate checkpoints on the `copd9`–`copd10` selection holdout via `eval/eval_copd_postcorr_landmark_checkpoints.py` (selecting `step_000025.trch` and $\alpha_r = 0.50$).

---

## Acknowledgements & License

- We thank the **MICCAI 2026 Learn2Reg / Learn2Breath** organizing committee, **NLST**, **COPDGene**, **DIR-Lab**, the authors of **uniGradICON**, and the authors of **Lung250M-4B** for their Apache-2.0 PyTorch CorrField implementation (bundled under `docker/third_party/Lung250M-4B/` with its original license).
- Released under the **Apache License 2.0** (`LICENSE`).

## Citation

```bibtex
@inproceedings{he2026learn2breath,
  title     = {Adapting uniGradICON for Respiratory Lung CT Registration with Correspondence-Guided SVF Refinement},
  author    = {He, Zhexi and Huang, Haolin and Wang, Qian},
  booktitle = {Proceedings of the Learn2Reg 2026 Challenge (MICCAI 2026)},
  series    = {Proceedings of Machine Learning Research},
  year      = {2026},
  publisher = {PMLR}
}
```
