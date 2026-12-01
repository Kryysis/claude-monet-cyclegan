# Monet-style Unpaired Image Translation — Consolidated Project

This repository consolidates the source code from the V2-backup and V3 archives for unpaired photo-to-Monet-style image translation using CycleGAN.

## Important architecture finding

- **V1** is a distinct generator topology: three downsampling stages and three upsampling stages, with nine residual blocks.
- **V2** has two downsampling stages and two upsampling stages, with nine residual blocks.
- **V3 uses the same generator topology as V2.** V3 is retained as an explicit versioned alias for experiment traceability. It is not an independent generator architecture.

The architectural comparison is therefore V1 vs V2. Do not describe V2 and V3 as different generator architectures in the report.

## Requirements

- Python **3.11 or newer**; Python 3.14.8 was used for the current project environment.
- PyTorch **2.15 or a compatible newer release**.
- For GPU training, an NVIDIA GPU and a CUDA-enabled PyTorch build compatible with the installed NVIDIA driver.
- For CPU use, the standard CPU PyTorch build is sufficient.

The project has been tested in this environment:

| Component | Tested version |
|---|---|
| Python | 3.14.8 |
| PyTorch | 2.15.0+cu132 |
| CUDA build reported by PyTorch | 13.2 |
| NumPy | 2.5.4 |
| Pillow | 13.0.0 |
| pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

This is one tested configuration, not a guarantee that every combination of Python, PyTorch, CUDA, drivers, and hardware will behave identically.

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/Kryysis/claude-monet-cyclegan.git
cd claude-monet-cyclegan
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

On macOS/Linux, activate it with:

```bash
source .venv/bin/activate
```

### 3. Install PyTorch for your machine

**CPU-only installation**

```powershell
python -m pip install torch
```

**NVIDIA GPU installation**

Use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) and select your operating system, pip, Python, and a CUDA build supported by your NVIDIA driver. Run the generated installation command inside the activated virtual environment.

Do not copy the CUDA build from another machine blindly: select a build appropriate for the target machine and driver.

### 4. Install project dependencies

For development and running the test suite:

```powershell
python -m pip install -r requirements-dev.txt
```

For normal project use without development tests:

```powershell
python -m pip install -r requirements.txt
```

The requirements files are organized as follows:

- `requirements.txt`: PyTorch, NumPy, Pillow, pandas, and Matplotlib.
- `requirements-dev.txt`: project requirements plus pytest.
- `requirements-fid.txt`: project requirements plus the optional TorchMetrics image dependencies for FID.

### 5. Verify the installation

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda)"
python scripts/verify_environment.py
python -m pytest -q
```

A CPU-only machine should report `CUDA available: False`; this is expected. The environment verification script checks model construction and tensor execution. It is not a full training run.

The repository includes a `pytest.ini` configuration so the standard test command discovers the project test suite without attempting to run the separate CUDA smoke test on CPU-only installations.

### Optional: install FID support

FID is not required for ordinary training or structural evaluation. To enable it:

```powershell
python -m pip install -r requirements-fid.txt
```

Then pass `--fid` to the evaluation command. The Monet validation reference set is small (approximately 30 paintings), so treat FID as exploratory and unstable at this sample size.

## Dataset placement

The dataset is not included in this repository. Place your 256x256 RGB images in:

```text
dataset/
├── monet/
│   └── *.jpg
└── photo/
    └── *.jpg
```

The loader supports JPG/JPEG/PNG/WEBP/BMP and verifies all images before training. Default mode expects 256x256. Use `--allow-resize` only if you deliberately want non-256 images resized.

## Controlled architecture comparison

The primary controlled architectural comparison is **V1 vs V2**. Both runs use fresh initialization and share the same training configuration and learning-rate schedule.

The controlled V1/V2 configuration includes:

- Deterministic 90/10 train/validation split (seed 42).
- Training-only resize 286 → random crop 256 → random horizontal flip.
- 50-image replay pools.
- Batch size 1.
- Adam, initial LR 2e-4, betas (0.5, 0.999).
- LSGAN adversarial objective and cycle L1 weight 10.
- No identity or structure loss.
- 40 epochs, with the same legacy learning-rate scheduler for both runs.
- Fresh model initialization for each run.

Run the experiments one at a time, from the project root:

```powershell
python scripts/train.py --experiment baseline_v1 --model-version v1 --seed 42 --checkpoint-root checkpoints_controlled
python scripts/train.py --experiment baseline_v2 --model-version v2 --seed 42 --checkpoint-root checkpoints_controlled
```

### The `baseline_v3` preset

The current code also provides a `baseline_v3` training preset:

```powershell
python scripts/train.py --experiment baseline_v3 --model-version v3 --seed 42 --checkpoint-root checkpoints_v3_new
```

It shares the deterministic split, training augmentation, replay-buffer configuration, and baseline loss configuration used by the other baseline presets. However, it uses a **separate corrected learning-rate scheduler**. V1 and V2 use the legacy scheduler, while the V3 preset uses the corrected V3-specific schedule.

Consequently, the V3 preset should not be treated as an exact scheduler-controlled counterpart to V1 and V2. It is retained as a separate experiment configuration and versioned reference.

### Historical V3 checkpoint

The historical V3 checkpoint was trained under a different protocol from the controlled V1/V2 runs. Its results are retained for reference and visual comparison, not as part of the controlled architectural comparison.

**Interpretation warning:** V2 and V3 have identical generator topology. A difference in their output does not establish that one generator architecture is superior. Comparisons involving the historical V3 checkpoint are descriptive because its training history and protocol differ from the controlled V1/V2 experiments.

Each training run writes its artifacts under the selected checkpoint root:

- `<checkpoint-root>/<experiment>/latest.pt`
- `<checkpoint-root>/<experiment>/history.csv`
- `<checkpoint-root>/<experiment>/validation_manifest.txt`
- `outputs/<experiment>/epoch_NNN/`

The default checkpoint root is `checkpoints`. The V1/V2 examples above explicitly use `checkpoints_controlled`, while the new V3 example uses `checkpoints_v3_new`.

The script refuses to overwrite an existing checkpoint. Back up or choose a different `--checkpoint-root` for a fresh run. Resume only with the same experiment and `--model-version`, using the original training configuration.

## Evaluation

After training, evaluate the corresponding controlled checkpoints:

```powershell
python scripts/evaluate.py --checkpoint checkpoints_controlled\baseline_v1\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v1.json
python scripts/evaluate.py --checkpoint checkpoints_controlled\baseline_v2\latest.pt --data-root dataset --limit 100 --output outputs\metrics\baseline_v2.json
```

If you have a historical V3 checkpoint available, you can evaluate it separately:

```powershell
python scripts/evaluate.py --checkpoint checkpoints\baseline_v3\latest.pt --data-root dataset --limit 100 --output outputs\metrics\historical_v3.json
```

The V3 command assumes that the checkpoint at that location is the historical V3 checkpoint. A newly trained `baseline_v3` run should be evaluated using its own checkpoint path and interpreted according to its training configuration and provenance.

The evaluation reports:

- Cycle MAE (reconstruction error).
- Coarse edge magnitude MAE.
- Coarse edge similarity.

Cycle MAE and edge-magnitude retention are evaluated on up to 704 held-out photos, subject to the configured evaluation limit and available validation data. FID uses the held-out Monet set as its reference distribution, which contains approximately 30 images.

These metrics do not measure Monet-style realism or artistic quality. Use fixed-input visual comparisons and report artifacts, colour coherence, and style strength separately.

### Visual comparison

To generate a side-by-side comparison using the controlled V1/V2 checkpoints and the historical V3 checkpoint:

```powershell
python analysis/compare_models.py `
  --v1-checkpoint checkpoints_controlled\baseline_v1\latest.pt `
  --v2-checkpoint checkpoints_controlled\baseline_v2\latest.pt `
  --historical-v3-checkpoint checkpoints\baseline_v3\latest.pt `
  --num-images 20 `
  --seed 43
```

The script saves a comparison grid, individual images, and a CSV manifest under `outputs/comparisons/`. The historical V3 comparison is descriptive, not a controlled architectural comparison.

## Results and provenance

The original `history v1.csv`, `history v2.csv`, and `history v3.csv` files are retained under `historical_results/`. They document previous runs and should not be overwritten by retraining. The previous runs used different training protocols, so do not claim they form a perfectly controlled comparison.

The controlled V1/V2 histories and validation manifests are stored under `results/controlled_histories/`. These files allow the training curves, held-out split, and experiment provenance to be inspected without distributing model checkpoints.

Training-curve plots are stored under `outputs/plots/`. Selected evaluation summaries and visual comparison artifacts are stored under `outputs/` where included in the repository.

Dataset files and model checkpoints are not distributed. Users must supply the dataset and train their own checkpoints to reproduce the experiments.

The original README and implementation notes are retained under `docs/` for provenance. Treat those as historical reference material; this root README describes the consolidated project.

## Code demonstration

Useful files:

- `models/generator_v1.py`, `models/generator_v2.py`, `models/generator_v3.py`
- `models/generator_registry.py`
- `models/cyclegan.py`
- `losses/objectives.py`
- `training/trainer.py`
- `scripts/train.py`
- `evaluation/evaluate.py`
- `analysis/compare_models.py`
- `analysis/plot_training.py`

Identity and structure loss experiment modes are present in the trainer, but this package does not claim they were trained. They must be run as separate experiments before being reported as results.

## Reproducibility and limitations

- Seeds are set for Python, NumPy, and PyTorch. Exact bit-for-bit results are not guaranteed across different hardware, drivers, CUDA builds, or library versions.
- A single seed does not establish statistical significance. Repeat comparisons with multiple seeds when resources permit.
- Cycle MAE measures reconstruction, not artistic quality.
- Edge similarity is coarse gradient-magnitude retention, not semantic object preservation.
- FID is exploratory with the small Monet validation reference set.
