# V3 implementation and audit notes

## What changed

- Added `baseline_v3` as a separate experiment name. It uses the existing V2 architecture and starts from fresh initialization; the CLI rejects `--init-from` for this mode.
- Added deterministic, per-domain 90/10 train/validation splits (seed 42 by default). Validation images are not sampled by the training loaders. Full held-out filenames are written to the validation manifest.
- Added training-only resize-286 / random-256-crop / random-horizontal-flip augmentation. Validation images are loaded without augmentation.
- Added separate 50-image replay pools for fake Monet and fake photo samples. Pool contents are saved and restored with full checkpoints.
- Added the V3-specific 40-epoch LR schedule: 20 constant-LR epochs, then 20 positive-LR decay epochs, with LR reaching zero after epoch 40.
- Updated evaluation so a V3 checkpoint is evaluated on its deterministic held-out photo split. Optional FID uses the corresponding held-out Monet split.
- Preserved legacy training data behavior and legacy scheduler semantics for `baseline`, `baseline_v2`, `identity`, and `structure` modes. Added backward-compatible loading for earlier full checkpoints whose config predates the V3 fields.
- Updated README instructions and added tests for splitting, augmentation, replay pools, checkpoint restoration, and the V3 schedule.

## Validation performed in this environment

- `python -m compileall -q .` — passed.
- `python -m pytest -q` — 13 passed.
- Ran a one-epoch V3 CPU smoke test on a tiny synthetic two-image-per-domain dataset. The run created the split, augmentation/replay-pool path, checkpoint, history, manifest, and sample outputs.
- Ran `scripts/evaluate.py` against that smoke checkpoint. It loaded the full checkpoint and evaluated the held-out photo image successfully.

The smoke run validates code paths only. It is not a model-quality result and must not be reported as an experiment finding.

## Research cautions

- V3 is a new training protocol relative to V1/V2. Historical V1/V2 results are useful context but are not a perfectly controlled comparison because they used the full dataset without the V3 augmentation/replay protocol.
- The current legacy `identity` and `structure` modes have not yet been converted into matched V3 variants. They should not be compared directly with V3 as an A/B/C ablation. Add matched identity/structure V3 modes after reviewing the V3 baseline.
- With 300 Monet paintings, a 10% held-out reference split contains about 30 paintings. FID from this small reference set is exploratory and statistically unstable.
- The replay pool and augmentation are standard CycleGAN training practices, not novelty claims. The structural-loss experiment remains a separate hypothesis to evaluate later.

## Run on the user's machine

From the project root, with the existing CUDA-enabled environment active:

```powershell
python -m pytest -q
python scripts/train.py --experiment baseline_v3 --seed 42
```

Resume an interrupted full V3 run with:

```powershell
python scripts/train.py --experiment baseline_v3 --resume checkpoints\baseline_v3\latest.pt
```

Evaluate after training:

```powershell
python scripts/evaluate.py --checkpoint checkpoints\baseline_v3\latest.pt --data-root dataset --limit 100
```
