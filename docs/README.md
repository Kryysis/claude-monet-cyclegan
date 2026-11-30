# Structure-Aware CycleGAN for Monet-Style Image Translation

A reproducible PyTorch project for unpaired photograph-to-Monet image translation. The project preserves the V2 ResNet/resize-convolution generator and 70x70-style PatchGAN discriminator, and provides controlled training configurations.

## Experiments

- **`baseline` / `baseline_v2`**: legacy training behavior (adversarial + cycle-consistency losses; no augmentation or replay pool).
- **`baseline_v3`**: fresh V2-architecture baseline with training-only augmentation, a held-out validation split, a 50-image replay pool per discriminator, and a 40-epoch learning-rate schedule.
- **`identity`**: baseline objective plus identity loss.
- **`structure`**: identity configuration plus coarse Sobel-gradient-magnitude consistency.

The structural term is an experimental hypothesis, not a claim of a novel general technique. It is intended to encourage coarse scene boundaries while allowing fine painterly texture to change. Its value must be judged from controlled results, not assumed.

## 1. Dataset

Put images here:

```text
dataset/
  monet/  # Monet paintings
  photo/  # ordinary photographs
```

Default strict mode requires 256x256 images. Supported extensions: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`. Every image is verified before training.

Run from the project root:

```powershell
python scripts/inspect_dataset.py
```

## 2. Environment setup (Windows)

Use the same Python interpreter/kernel that successfully ran your existing CycleGAN project if possible. Do not reinstall or downgrade a working CUDA-enabled PyTorch build. First verify it:

```powershell
python --version
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Install the remaining requirements and run checks:

```powershell
pip install -r requirements.txt
python scripts/verify_environment.py
python -m pytest -q
```

The architecture smoke test checks tensor shapes and finite outputs; it does not perform optimizer updates.

## 3. V3 training protocol

V3 is deliberately trained **from fresh initialization**. It does not load V1 or V2 weights. It uses the V2 model architecture and retains:

- 256x256 RGB input and output;
- two downsampling stages and nine residual blocks in each generator;
- the existing PatchGAN discriminators and LSGAN objective;
- cycle-consistency weight 10;
- Adam with learning rate 2e-4 and betas (0.5, 0.999);
- batch size 1 and AMP when CUDA is available.

V3 adds only the following training-protocol changes:

1. **Training augmentation:** resize to 286x286, random crop to 256x256, then random horizontal flip. This is applied independently to each domain and only to training images.
2. **Held-out split:** a deterministic 90/10 split is made separately for Monet and photo folders using seed 42. Held-out files are not used for gradient updates. The exact filenames are written to `checkpoints/baseline_v3/validation_manifest.txt`.
3. **Replay pool:** each discriminator receives generated images from a pool of up to 50 previously generated samples per domain, using the standard CycleGAN image-pool replacement scheme. Pool contents are saved in checkpoints so a resumed run can continue correctly.
4. **Learning-rate schedule:** 40 epochs total; epochs 1–20 use the initial learning rate, and epochs 21–40 linearly decay it toward zero. The final positive learning rate is used for epoch 40; the scheduler reaches zero after that epoch.

Run V3:

```powershell
python scripts/train.py --experiment baseline_v3 --seed 42
```

This defaults to 40 epochs. To run a short smoke test only, use `--epochs 1`; do not treat that as the research run.

The V3 run creates separate files under:

- `checkpoints/baseline_v3/latest.pt`
- `checkpoints/baseline_v3/history.csv`
- `checkpoints/baseline_v3/validation_manifest.txt`
- `outputs/baseline_v3/epoch_NNN/`

The training script refuses to overwrite an existing `latest.pt`. To resume an interrupted V3 run, use:

```powershell
python scripts/train.py --experiment baseline_v3 --resume checkpoints\baseline_v3\latest.pt
```

Keep a backup of important checkpoints outside the project folder. A V3 run must not use `--init-from`; it is intentionally independent of earlier weights.

## 4. Earlier experiment modes

The original `baseline`, `baseline_v2`, `identity`, and `structure` modes retain their previous data behavior and objective definitions. Their fixed visual samples are useful for tracking, but the legacy modes do not reserve a held-out validation split. Do not label their old sample folders as held-out validation results.

The existing `identity` and `structure` modes are legacy configurations; they do not yet share V3's held-out split, augmentation, replay pool, or 40-epoch schedule. Do not compare them directly against V3 as a controlled A/B/C experiment. The next research step, after inspecting V3, is to add matched V3 identity and V3 structure variants that share the exact V3 data split and training protocol.

## 5. Evaluation

Evaluate V3 on its deterministic held-out photo subset:

```powershell
python scripts/evaluate.py --checkpoint checkpoints\baseline_v3\latest.pt --data-root dataset --limit 100
```

The evaluation reports cycle MAE and coarse edge-magnitude similarity. These measure reconstruction and coarse structure retention; neither measures artistic quality or Monet-style realism.

Optional FID:

```powershell
pip install 'torchmetrics[image]'
python scripts/evaluate.py --checkpoint checkpoints\baseline_v3\latest.pt --data-root dataset --limit 100 --fid
```

**Important limitation:** with a 10% holdout, the 300-image Monet set contributes only about 30 held-out paintings. FID computed from so few reference images is highly variable and should be treated as exploratory, not decisive. Report the sample count and identical preprocessing for every compared model. Human visual assessment of style, composition, color coherence, and artifacts remains necessary.

## 6. Interpretation and research safeguards

- Do not compare runs using losses alone; inspect fixed outputs and use the same evaluation filenames.
- A lower cycle loss does not prove better artistic translation.
- Coarse edge similarity does not prove perceptual content preservation.
- The replay pool and augmentation are standard training choices, not claims of novelty.
- V3 changes the training protocol relative to V1/V2, so historical results are useful context but not a perfectly controlled ablation. For a clean comparison, retrain the relevant controls with the same split and protocol.
- The structural loss may preserve coarse boundaries, or it may constrain style transfer too strongly. Report negative findings honestly.
