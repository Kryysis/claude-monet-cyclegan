# Monet-style Unpaired Image Translation — Consolidated Project

This package consolidates the source code from the V2-backup and V3 archives.

## Important architecture finding

- **V1** is a distinct generator topology: three downsampling stages and three upsampling stages, with nine residual blocks.
- **V2** has two downsampling stages and two upsampling stages, with nine residual blocks.
- **V3 uses the same generator topology as V2.** V3 is distinguished by its training protocol (training-only augmentation, deterministic 90/10 holdout, replay pools, and a 40-epoch learning-rate schedule), not by a third distinct generator architecture.

The V3 generator module is kept as an explicit versioned alias for experiment traceability. It is not an independent architecture. Do not describe V2 and V3 as different generator architectures in the report.

## Dataset placement

Place your existing 256x256 RGB images in:

```text
dataset/
  monet/
    *.jpg
  photo/
    *.jpg
```

The loader supports JPG/JPEG/PNG/WEBP/BMP and verifies all images before training. Default mode expects 256x256. Use `--allow-resize` only if you deliberately want non-256 images resized.

## Environment

Use the already-working CUDA-enabled Python environment on your machine. Do not reinstall PyTorch if CUDA currently works.

```powershell
.\.venv\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
pip install -r requirements.txt
python -m pytest -q
```

## Controlled architecture comparison

The comparison presets `baseline_v1`, `baseline_v2`, and `baseline_v3` all use the **same V3-style training protocol**:
- deterministic 90/10 train/validation split (seed 42);
- training-only resize 286 -> random crop 256 -> random horizontal flip;
- 50-image replay pools;
- batch size 1;
- Adam, LR 2e-4, betas (0.5, 0.999);
- LSGAN adversarial objective and cycle L1 weight 10;
- 40 epochs by default, with the same LR schedule;
- fresh initialization for every run.

Run one at a time, from the project root:

```powershell
python scripts/train.py --experiment baseline_v1 --model-version v1 --seed 42
python scripts/train.py --experiment baseline_v2 --model-version v2 --seed 42
python scripts/train.py --experiment baseline_v3 --model-version v3 --seed 42
```

**Interpretation warning:** V2 and V3 have identical generator topology. These two runs therefore compare repeatability / run variation under the same architecture and protocol, not two architecture variants. For a clean architecture study, the meaningful architectural comparison is V1 vs V2. V3 is retained as the named V3 reference/protocol run from the prior project history.

Each run writes:
- `checkpoints/<experiment>/latest.pt`
- `checkpoints/<experiment>/history.csv`
- `checkpoints/<experiment>/validation_manifest.txt`
- `outputs/<experiment>/epoch_NNN/`

The script refuses to overwrite an existing checkpoint. Back up or choose a different `--checkpoint-root` for a fresh run. Resume only with the same experiment and `--model-version`.

## Evaluation

After each run:

```powershell
python scripts/evaluate.py --checkpoint checkpoints\baseline_v1\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v1.json
python scripts/evaluate.py --checkpoint checkpoints\baseline_v2\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v2.json
python scripts/evaluate.py --checkpoint checkpoints\baseline_v3\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v3.json
```

All controlled runs use the same deterministic held-out split. Metrics include:
- cycle MAE (reconstruction error);
- coarse edge magnitude MAE;
- coarse edge similarity.

These metrics do not measure Monet-style realism or artistic quality. Use fixed-input visual comparisons and report artifacts, colour coherence and style strength separately.

Optional FID is available with `--fid` after installing `torchmetrics[image]`, but the Monet validation set is only about 30 paintings. Treat FID as exploratory and unstable at that sample size.

## Results and provenance

The original `history v1.csv`, `history v2.csv`, and `history v3.csv` files are retained under `historical_results/`. They document the previous runs and should not be overwritten by retraining. The previous runs used different training protocols, so do not claim they form a perfectly controlled comparison.

The original README and implementation notes are retained as `docs/` for provenance. Consult the source and the notes when writing the final report.

## Code demonstration

Useful files:
- `models/generator_v1.py`, `models/generator_v2.py`, `models/generator_v3.py`
- `models/generator_registry.py`
- `models/cyclegan.py`
- `losses/objectives.py`
- `training/trainer.py`
- `scripts/train.py`
- `evaluation/evaluate.py`

Identity and structure loss experiment modes are present in the trainer, but this package does not claim they were trained. They must be run as separate controlled experiments before being reported as results.
