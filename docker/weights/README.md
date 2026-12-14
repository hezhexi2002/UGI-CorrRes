# Model Checkpoints

Binary model checkpoints (`.trch`) are not stored directly in Git history. To build the Docker image or run standalone inference, place the two checkpoints produced by the Stage 1 and Stage 3b training pipeline in this directory:

1. `unigradicon_copd_step_000400.trch` (Stage 1 COPD-adapted uniGradICON, 400 updates)
2. `postcorr_landmark_step_000025.trch` (Stage 3b post-CorrField residual 3D U-Net, step 25)

`SHA256SUMS` and `POSTCORR_LANDMARK_CHECKPOINT.sha256` identify the original submission files. Use the command below only if you already have the two submitted checkpoints. A new training run can produce different model parameters and serialized files. Keep its digests in a separate manifest.

```bash
(cd docker/weights && sha256sum -c SHA256SUMS)
```

The Dockerfile copies a historical residual digest from this directory. For a local rebuild with new weights, work in a copy of the build context and update that digest in the copy. The Dockerfile does not verify the files automatically. Load only trusted checkpoints. Training files can include optimizer state and local metadata. Do not commit them.
