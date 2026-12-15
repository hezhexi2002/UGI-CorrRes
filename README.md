# UGI-CorrRes for Learn2Breath

**Refining uniGradICON for Lung CT Registration with Sparse Correspondences and Learned Residual Velocity Fields**

**Registration pipeline implemented by Zhexi He** · Learn2Reg 2026, Task 2

This is the image-only **test submission**. Given an inspiratory CT (fixed) and an expiratory CT (moving), it returns a pull displacement field on the inspiratory grid. Neither labels nor landmarks are inputs at inference. Our separate validation entry used the released annotations for per-pair refinement and selection.

**What is available.** The source code, training configurations and submission digests are included. Neither medical data nor the two trained checkpoints are distributed here. A clean checkout can run the CPU checks below. Inference requires both checkpoints and a CUDA GPU. Re-training requires access to NLST and DIR-Lab. The hidden test set remains with the organizers.

## Method

1. **Initialization.** We continued the public uniGradICON weights on all 200 Learn2Breath NLST training pairs for two epochs and used update 350. We then adapted the model on DIR-Lab COPD cases 1–8 for 400 unsupervised updates.
2. **Per-pair refinement.** CorrField matches keypoints in CT-derived lung masks. We fit a stationary velocity field (SVF) on a 28 × 24 × 28 control grid for 80 Adam updates, scale the velocity by 1.20 and integrate it with six scaling-and-squaring steps.
3. **Residual correction.** We pretrained a six-channel MONAI 3D U-Net on image-derived matches, reset the output projections and fine-tuned on landmarks from cases 1–8. Cases 9 and 10 guided the choice of update 25 and residual scale 0.50. Training used a fixed 112 × 96 × 112 lattice. Inference uses half the native dimensions, rounded down, with network inputs padded to multiples of 16.

## Official results on 200 hidden COPDGene pairs

The [organizers’ results](https://github.com/MFaizyabAli/Learn2Reg26_L2B/tree/main/Learn2Breath_TestPhase_Results) report these cohort means and significance scores for `hemoyang1999`. The final score uses the geometric mean of the four significance components.

| Metric | Result | Notes |
|---|---:|---|
| Rank | **4 / 16** | Score 67.56, 95% bootstrap rank interval 4–5 |
| Five-lobe Dice | 0.910 | Lobar score 0.625 |
| Fissure ASD / HD95 | 5.23 / 18.6 mm | Fissure score 0.656 |
| Mean %NDV | 0.0000% | At published precision, before adjustment. Joint highest folding score (0.8125) |
| Costophrenic ASD / HD95 | 1.18 / 6.2 mm | Costophrenic score 0.625 |

**Local timing on 10 labeled NLST pairs.** The converted Singularity image averaged 47.2 ± 0.4 s per pair on one A100 40 GB with 4,856 MiB peak GPU use. The frozen image-only method reached a lobar Dice of 0.94658 on these pairs. The annotation-assisted validation entry reached 0.99076 under a different protocol.

## Environment

For training and evaluation, use a clean Python 3.11 environment. On a CUDA host, select a PyTorch build compatible with the driver. From the repository root, run the following in Bash.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
python -m pip check
PYTHONPATH=training:docker:eval python -m unittest discover -s tests -v
```

The archived Dockerfile documents the submission environment. It installed MONAI 1.5.1 with `--no-deps` alongside PyTorch 2.3.1. This combination ran in the original image, although MONAI declares PyTorch ≥ 2.4.1. The separate training requirements use PyTorch 2.6.0. A rebuild can differ from the submitted image.

## Repository Structure

```text
UGI-CorrRes/
├── docker/                                 # Test-phase Dockerfile and standalone inference
│   ├── Dockerfile                          # CUDA 12.1.1 / PyTorch 2.3.1 / uniGradICON 1.0.4 / MONAI 1.5.1
│   ├── requirements.txt
│   ├── infer_l2b_copd_postcorr.py          # Container entrypoint (/app/infer_l2b.py)
│   ├── infer_l2b_copd_fixed.py             # Stage 1 + Stage 2 helper (exact frozen SHA-256 cf5a04bc...)
│   ├── postcorr_residual.py                # Stage 3 residual SVF inference helper
│   ├── corrfield_anchor_svf.py             # Symmetric CorrField anchor extraction & SVF fitting
│   ├── third_party/Lung250M-4B/            # Bundled Apache-2.0 PyTorch CorrField implementation
│   └── weights/                            # Checkpoint placement instructions & SHA256SUMS
├── training/                               # Training scripts for UGI-CorrRes
│   ├── convert_dirlab_copd.py              # Raw DIR-Lab IMG to native NIfTI in HU
│   ├── train_nlst_unigradicon.py           # NLST continuation, 400 updates, select 350
│   ├── train_copd_mixed_unigradicon.py     # Stage 1 unsupervised COPD continuation
│   ├── setup_experiment.py                 # Deterministic 160/40 NLST split + COPD train/holdout views
│   ├── cache_unigradicon_residual_training.py
│   ├── cache_corrfield_residual_teachers.py
│   ├── merge_and_build_views.py            # Builds once / x4 / x8 COPD oversampling views
│   ├── residual_svf_utils.py               # Shared geometry, SVF integration, and loss functions
│   ├── train_blind_residual_svf.py         # Stage 3a CT-only CorrField teacher pretraining
│   └── train_copd_postcorr_landmark_residual.py  # Stage 3b landmark fine-tuning
├── configs/                                # Reference settings, not parsed by the CLIs
│   ├── stage1_copd_only_s400.json
│   ├── stage3a_x8_aw2_syn010.json
│   └── stage3b_postcorr_landmark.json
└── eval/                                   # DIR-Lab TRE & Learn2Breath validation evaluation scripts
    ├── eval_dirlab_copd_tre.py              # Export native Stage 1 fields
    ├── eval_copd_postcorr_landmark_checkpoints.py
    ├── summarize_loo.py                     # Separate LOO and selection diagnostics
    ├── score_dirlab_dvf_tre.py
    ├── score_l2b.py
    ├── score_l2b_official_exact.py         # NLST validation reconstruction
    ├── score_l2b_test_metrics.py           # Local NLST surface and folding diagnostics
    └── score_dvf_folding_dir.py            # DIR-Lab full-field folding
```

---

## Container Build & Inference

### 1. Frozen Script Identity

The following four files match the submitted container. The hashes below identify the original code.

| File (in `docker/`) | Container Path | SHA-256 |
|---|---|---|
| `infer_l2b_copd_postcorr.py` | `/app/infer_l2b.py` | `3e0741221d909103222395e4140b1af79e260d3a4d3bf95abd84733fa4b51eb5` |
| `infer_l2b_copd_fixed.py` | `/app/infer_l2b_copd_fixed.py` | `cf5a04bc8406c346bc57f626f6cf09ef61da312746c320ef67ab7967cfdcb5c3` |
| `postcorr_residual.py` | `/app/postcorr_residual.py` | `166dace2d2437346994c49183a2b0739060096a1b559abe49185d3fb3abeb0a4` |
| `corrfield_anchor_svf.py` | `/app/corrfield_anchor_svf.py` | `ec34db6aef1cfd4f6ec0219ed2afdd6d246366b4c8be88186e885cc118974126` |

### 2. Build with network access and run offline

Place both checkpoints in `docker/weights/` using the [documented filenames](docker/weights/README.md). The base image, apt packages and Python wheels require network access during the build unless cached. Only inference runs offline. Use a `linux/amd64` CUDA host, a writable output directory and NIfTI inputs in HU with matching grids. The first path is fixed INSP, followed by moving EXP.

```bash
docker build -t ugi-corrres:latest docker/

docker run --rm --gpus all --network none \
  -v /path/to/input:/input:ro \
  -v /path/to/output:/output \
  ugi-corrres:latest \
  /input/INSP.nii.gz /input/EXP.nii.gz /output/DVF.nii.gz
```

The output is a channel-first `float32` array of shape `(3, X, Y, Z)` with the fixed affine. To sample EXP at a fixed voxel `x`, use `x + u(x)` in full-resolution voxel units.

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

Run the following steps in order from the repository root in the same Bash session. Start with an empty `runs/` directory. Several scripts refuse to overwrite checkpoints, and caches can be reused silently. The configuration files document the runs. Pass their settings through CLI flags.

The training and export scripts call `unigradicon.get_unigradicon()`, which checks for `network_weights/unigradicon1.0/Step_2_final.trch` relative to the working directory. For offline training, cache the [upstream public initialization](https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch) there in advance. This initialization is distinct from our NLST and COPD continuations. Only load checkpoints you trust.

Set the first three dataset paths below. Use the 200 NLST training pairs, the ten native DIR-Lab CT pairs in HU with their original spacing, and the corresponding one-based landmark files. The Stage 3a pair cache includes DIR-Lab cases 1–8. The Stage 2 field cache covers cases 1–10 for training and evaluation.

```bash
export PYTHONPATH=training:docker:eval
nlst=/path/to/nlst_training
copd=/path/to/dirlab_nifti
landmarks=/path/to/dirlab_raw
distill="$PWD/runs/distill"
corrfield="$PWD/docker/third_party/Lung250M-4B/corrfield"
```

Input names follow `NLST_0011_INSP.nii.gz`, `COPD_0001_INSP.nii.gz` and the matching `EXP` volumes. The raw directory contains `copd1/copd1_iBHCT.img`, `copd1/copd1_300_iBH_xyz_r1.txt` and their `eBH` counterparts for each case. If starting with the original raw IMG files, choose a new output folder and run the following conversion once. This reads little-endian int16 in ZYX order, transposes to XYZ and subtracts 1024 to produce HU. Skip this step if your NIfTI volumes already use HU.

```bash
python training/convert_dirlab_copd.py "$landmarks" "$copd"
```

### NLST initialization

Continue the pretrained network for two epochs and select the checkpoint at update 350. This step clips and scales CT intensities before resizing. The subsequent COPD training step resizes first.

```bash
python training/train_nlst_unigradicon.py \
  --train-root "$nlst" --checkpoint-dir runs/nlst/checkpoints \
  --epochs 2 --batch-size 1 --lr 1e-5 --checkpoint-every-steps 50 --seed 2026
```

### Stage 1: Unsupervised COPD Continuation (`configs/stage1_copd_only_s400.json`)

```bash
python training/train_copd_mixed_unigradicon.py \
  --official-root "$nlst" \
  --copd-root "$copd" \
  --initial-weights runs/nlst/checkpoints/step_000350.trch \
  --output-dir runs/stage1_copd_s400 \
  --max-steps 400 --official-steps-per-copd 0 \
  --copd-val-cases 9 10 --batch-size 1 --lr 1e-6 --seed 2026
```

### Stage 3a: CT-Only CorrField Teacher Pretraining (`configs/stage3a_x8_aw2_syn010.json`)

Cache the initial fields for all 208 pairs (200 NLST and eight DIR-Lab). Merge the four shards before extracting teachers. The teacher uses spacing 4 and patch radius 2. Hold out the 40 NLST pairs listed by the setup script when fitting Stage 3a.

```bash
ugi=runs/stage1_copd_s400/checkpoints/step_000400.trch
python training/setup_experiment.py --project "$distill" --official-root "$nlst" --copd-root "$copd"
for shard in 1 2 3 4; do
  python training/cache_unigradicon_residual_training.py \
    --training-root "$distill/training_view" --weights "$ugi" \
    --subject-list "$distill/subject_lists/cache_shard_${shard}.txt" \
    --output-dir "$distill/pair_cache_shards/shard_${shard}"
done
python training/merge_and_build_views.py --project "$distill" --merge-only
python training/cache_corrfield_residual_teachers.py \
  --pair-cache-dir "$distill/pair_cache_base/cases" --corrfield-dir "$corrfield" \
  --output-dir "$distill/teacher_full208" --search-radius 5 --keypoint-spacing 4 --patch-radius 2
python training/merge_and_build_views.py --project "$distill"
```

Pretrain for 800 updates using both directions of each pair. The x8 view has 264 entries. Reserving 40 NLST pairs leaves 224 training entries (160 NLST and eight copies of each of eight DIR-Lab cases). The monitoring loop uses up to 20 of those 40 pairs. Use the supplied validation list to keep all aliases on the training side.

```bash
PYTHONPATH=training:docker python training/train_blind_residual_svf.py \
  --cache-dir runs/distill/datasets/x8/cache \
  --teacher-dir runs/distill/datasets/x8/teacher \
  --val-subject-list runs/distill/subject_lists/official_val40.txt \
  --output-dir runs/x8_aw2_syn010 \
  --validation-max-cases 20 --checkpoint-every 200 --validate-every 200 \
  --max-steps 800 --val-count 40 --batch-size 1 --lr 1e-4 \
  --channels 16 32 64 96 --max-velocity 4.0 \
  --anchor-weight 2.0 --anchor-beta 0.75 --synthetic-weight 0.10 --seed 2026
```

### Cache the Stage 2 inputs for landmark fine-tuning

The matched comparison uses precomputed ITK initializations and native DIR-Lab grids. This command exports all ten cases with the same ITK wrapper. The original runs exported the two selection cases separately. Regenerated fields can differ from both the archived cache and the direct tensor path in the test container. The export reports landmark errors for diagnostics only. No landmarks enter CorrField.

```bash
view="$PWD/runs/dirlab"
direct="$PWD/runs/stage2_corrfield_alpha1p20"
mkdir -p "$view/ct_data" "$direct"
subjects=()
for i in {1..10}; do
  id=$((9000+i))
  subjects+=("$id")
  for phase in INSP EXP; do
    printf -v file 'COPD_%04d_%s.nii.gz' "$i" "$phase"
    ln -s "$copd/$file" "$view/ct_data/NLST_${id}_${phase}.nii.gz"
  done
done
python eval/eval_dirlab_copd_tre.py --copd-root "$copd" --raw-root "$landmarks" \
  --weights "$ugi" --cases {1..10} --output-dir "$view/initial" --json-out "$view/initial.json"
python docker/corrfield_anchor_svf.py --val-root "$view" --init-pred-dir "$view/initial" \
  --corrfield-dir "$corrfield" --output-dir "$view/refined" --subjects "${subjects[@]}" \
  --configs anchor --search-radius 5 --keypoint-spacing 3 --patch-radius 3 \
  --control-size 28 24 28 --iterations 80 --lr 0.05 --alphas 1.20
for id in "${subjects[@]}"; do
  field="NLST_${id}_DVF.nii.gz"
  test -s "$view/refined/$id/anchor/alpha_1p20/$field" || exit 1
  ln -s "$view/refined/$id/anchor/alpha_1p20/$field" "$direct/$field"
done
```

### Stage 3b: Post-CorrField Landmark Fine-Tuning (`configs/stage3b_postcorr_landmark.json`)

```bash
PYTHONPATH=training:docker python training/train_copd_postcorr_landmark_residual.py \
  --cache-dir runs/distill/datasets/x8/cache \
  --direct-pred-dir runs/stage2_corrfield_alpha1p20 \
  --raw-root "$landmarks" \
  --nifti-root "$copd" \
  --feature-checkpoint runs/x8_aw2_syn010/checkpoints/step_000800.trch \
  --output-dir runs/stage3b_postcorr_landmark \
  --cases 1 2 3 4 5 6 7 8 --max-steps 150 --lr 2e-5 \
  --max-velocity 2.0 --smooth-weight 0.05 --jac-weight 10.0 \
  --velocity-weight 0.10 --checkpoint-every 25 --seed 2026
```

Select the checkpoint and residual scale on cases 9–10. The submitted configuration used update 25 of the 150-update schedule and a residual scale of 0.50. The eight leave-one-out fits for development used separate 25-update schedules with Stage 1 and Stage 3a frozen.

```bash
python eval/eval_copd_postcorr_landmark_checkpoints.py \
  --val-root "$view" --direct-pred-dir "$direct" --raw-root "$landmarks" --nifti-root "$copd" \
  --checkpoint-dir runs/stage3b_postcorr_landmark/checkpoints --steps 25 50 75 100 125 150 \
  --alphas 0.25 0.50 0.75 1.00 --cases 9 10 --json-out runs/selection.json
```

For a local rebuild, copy the Stage 1 `step_000400.trch` and Stage 3b `step_000025.trch` checkpoints into `docker/weights/` under the filenames in [the weight instructions](docker/weights/README.md). Keep their hashes separate from the archived submission digests.

## Evaluation

### DIR-Lab development

Run these commands after creating the native Stage 2 predictions above. Field names are `NLST_9001_DVF.nii.gz` through `NLST_9010_DVF.nii.gz`. The TRE scorer subtracts one from each original XYZ coordinate before sampling. In `tre.json`, use `subject_summary` for the mean and population SD of case means in mm. The legacy `aggregate` pools all landmarks. The full-field folding script counts non-positive central-difference Jacobians excluding the one-voxel border.

```bash
python eval/score_dirlab_dvf_tre.py --pred-dir "$direct" --copd-root "$copd" \
  --raw-root "$landmarks" --cases {1..10} --json-out runs/tre.json
python eval/score_dvf_folding_dir.py --pred-dir "$direct" --subjects "${subjects[@]}" \
  --json-out runs/full_field_folding.json
```

**Leave-one-out landmark fits.** For each of cases 1–8, train Stage 3b again with that case omitted. The same Stage 1 and Stage 3a weights are used in every fold. The held-out image pair was seen in earlier unsupervised stages. Each fold uses a 25-update schedule, not the first 25 updates of the longer training run.

```bash
for held in {1..8}; do
  fit=()
  for i in {1..8}; do
    if [[ "$i" != "$held" ]]; then fit+=("$i"); fi
  done
  fold="runs/loo/$held"
  python training/train_copd_postcorr_landmark_residual.py \
    --cache-dir "$distill/datasets/x8/cache" --direct-pred-dir "$direct" \
    --raw-root "$landmarks" --nifti-root "$copd" \
    --feature-checkpoint runs/x8_aw2_syn010/checkpoints/step_000800.trch \
    --output-dir "$fold" --cases "${fit[@]}" --max-steps 25 --checkpoint-every 25 \
    --lr 2e-5 --max-velocity 2.0 --smooth-weight 0.05 --jac-weight 10 \
    --velocity-weight 0.10 --seed 2026 || exit 1
  python eval/eval_copd_postcorr_landmark_checkpoints.py \
    --val-root "$view" --direct-pred-dir "$direct" --raw-root "$landmarks" \
    --nifti-root "$copd" --checkpoint-dir "$fold/checkpoints" --steps 25 \
    --alphas 0.50 --cases "$held" --json-out "$fold/result.json" || exit 1
done
python eval/summarize_loo.py --folds runs/loo --selection runs/selection.json
```

In the original eight folds, mean TRE fell from 3.585 to 3.463 mm. Including the two selection cases gives 3.744 to 3.635 mm as a development estimate. Evaluating the frozen fitted model on all ten cases includes its eight training cases. The latter diagnostic (3.595 mm) does not estimate performance on unseen patients.

### NLST validation

Provide a validation root with `ct_data/NLST_0001_INSP.nii.gz` and `seg_net/NLST_0001_{INSP,EXP}_{lobe,fissure}.nii.gz` for each case. Under the predictions directory put `NLST_0001_DVF.nii.gz` through `NLST_0010_DVF.nii.gz`, generated by running image-only inference for each pair. The challenge lattice is 224 × 192 × 224 with 1.5 mm isotropic spacing. Each displacement is expressed in full-resolution voxels.

```bash
val=/path/to/validation
pred=/path/to/nlst_predictions
python eval/score_l2b_official_exact.py --val-root "$val" --pred-dir "$pred" \
  --device cpu --json-out runs/validation.json
python eval/score_l2b_test_metrics.py --val-root "$val" --pred-dir "$pred" \
  --subjects {0001..0010} --device cpu --json-out runs/local_surfaces.json
```

The first command reconstructs the validation score from five-lobe Dice and central-difference folding inside the fixed lobe mask. The second computes additional local surface diagnostics using pooled bidirectional distances. Its costophrenic ROI is approximate. Neither command implements the private COPDGene evaluation. The older `eval/score_l2b.py` CLI is only for the historical PSMAReg proxy and needs the separate PSMAReg `digital_diffeomorphism.py` via `--scorer-dir`.

## Implementation limits

- The original lung mask helper can include background when only one foreground component survives HU thresholding. We observed no such input among 420 NLST and 20 DIR-Lab scans. We could not inspect the hidden scans. The four archived inference files preserve this behavior.
- Field composition and landmark sampling use corner alignment. The image, mask and descriptor warps use the same normalized grid with corner alignment disabled. Even with zero displacement the sample coordinates can differ from voxel centers by up to half a voxel per axis. Changing this convention would define a different method.

## Acknowledgements & License

- We thank the **MICCAI 2026 Learn2Reg / Learn2Breath** organizing committee, **NLST**, **COPDGene**, **DIR-Lab**, the authors of **uniGradICON**, and the authors of **Lung250M-4B** for their PyTorch CorrField implementation. The [upstream code](https://github.com/multimodallearning/Lung250M-4B/tree/53598ca8f64b13aeb774bc6e6ace486f78d73688/corrfield) is bundled under `docker/third_party/Lung250M-4B/` with the original Apache-2.0 license.
- Released under the **Apache License 2.0** (`LICENSE`).

## Paper citation (provisional)

Please cite the paper below if you use this implementation. Publication details may change when the proceedings appear.

```bibtex
@inproceedings{he2026learn2breath,
  title     = {Refining {uniGradICON} for Lung {CT} Registration with Sparse Correspondences and Learned Residual Velocity Fields},
  author    = {He, Zhexi and Huang, Haolin and Zhai, Weihao and Ni, Qionghua and Fan, Li and Wang, Qian},
  booktitle = {Proceedings of the Learn2Reg 2026 Challenge (MICCAI 2026)},
  series    = {Proceedings of Machine Learning Research},
  year      = {2026},
  publisher = {PMLR}
}
```
