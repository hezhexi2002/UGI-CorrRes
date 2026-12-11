# Model Checkpoints

Binary model checkpoints (`.trch`) are not stored directly in Git history. To build the Docker image or run standalone inference, place the two checkpoints produced by the Stage 1 and Stage 3b training pipeline in this directory:

1. `unigradicon_copd_step_000400.trch` (Stage 1 COPD-adapted uniGradICON, 400 updates)
2. `postcorr_landmark_step_000025.trch` (Stage 3b post-CorrField residual 3D U-Net, step 25)

Verify integrity against the frozen Learn2Breath test-phase container digests:

```bash
cd docker/weights
sha256sum -c SHA256SUMS
```
