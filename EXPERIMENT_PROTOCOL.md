# Experiment strategy and comparison protocol

## What is genuinely different?

| Run label | Generator topology | Protocol | Role |
|---|---|---|---|
| baseline_v1 | V1: 3 down / 3 up | Controlled V3 protocol | Architecture comparison |
| baseline_v2 | V2: 2 down / 2 up | Controlled V3 protocol | Architecture comparison |
| baseline_v3 | Same topology as V2 | Controlled V3 protocol | Named V3 reference/repeat run |

V2 and V3 are the same generator implementation in the supplied archives. Do not count them as different architecture variants. A V2-vs-V3 run can quantify run-to-run variability or reproduce the prior V3 reference, but cannot isolate an architecture change.

## Keep fixed across controlled runs

- Dataset contents and sorted filename order
- 90/10 deterministic split, seed 42
- Training augmentation: resize 286, random crop 256, random horizontal flip
- Image size 256x256 RGB, batch size 1
- Same discriminator, LSGAN loss, cycle weight, optimizer and LR schedule
- Same epoch count and seed
- Fresh initialization for each run

## Training commands

Run one at a time:

```powershell
python scripts/train.py --experiment baseline_v1 --model-version v1 --seed 42 --epochs 40
python scripts/train.py --experiment baseline_v2 --model-version v2 --seed 42 --epochs 40
python scripts/train.py --experiment baseline_v3 --model-version v3 --seed 42 --epochs 40
```

Because V2 and V3 are architecturally identical, the primary controlled architecture comparison is V1 vs V2. The third run is useful as a repeat/reference, not as a third architecture.

## Evaluate each checkpoint on the identical held-out split

```powershell
python scripts/evaluate.py --checkpoint checkpoints\baseline_v1\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v1.json
python scripts/evaluate.py --checkpoint checkpoints\baseline_v2\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v2.json
python scripts/evaluate.py --checkpoint checkpoints\baseline_v3\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v3.json
```

Cycle MAE and edge-magnitude retention are evaluated on up to 704 held-out photos (subject to the configured evaluation limit and available validation data). FID uses the held-out Monet set as its reference distribution, which contains approximately 30 images. Neither metric directly measures artistic style quality or human perceptual preference. Compare exact per-image filenames and fixed sample outputs.

## Report the limitations

- Historical V1/V2/V3 training histories came from differing protocols and are not a fair controlled comparison.
- V3's held-out Monet set is small (approximately 30 images); FID is exploratory at that size.
- Cycle MAE is reconstruction, not artistic quality.
- Edge similarity is coarse gradient magnitude retention, not semantic object preservation.
- A single seed does not establish statistical significance. If time allows, repeat the architecture comparison with multiple seeds; otherwise disclose the single-seed limitation.
