# Monet-style Unpaired Image Translation — Consolidated Project

This repository consolidates the source code from the V2-backup and V3 archives for unpaired photo-to-Monet-style image translation using CycleGAN.

## Important architecture finding

- **V1** is a distinct generator topology: three downsampling stages and three upsampling stages, with nine residual blocks.
- **V2** has two downsampling stages and two upsampling stages, with nine residual blocks.
- **V3 uses the same generator topology as V2.** V3 is distinguished by its training protocol (training-only augmentation, deterministic 90/10 holdout, replay pools, and a 40-epoch learning-rate schedule), not by a third distinct generator architecture.

The V3 generator module is kept as an explicit versioned alias for experiment traceability. It is not an independent architecture. Do not describe V2 and V3 as different generator architectures in the report.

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
  monet/
    *.jpg
  photo/
    *.jpg
```

The loader supports JPG/JPEG/PNG/WEBP/BMP and verifies all images before training. Default mode expects 256x256. Use `--allow-resize` only if you deliberately want non-256 images resized.

## Controlled architecture comparison

The comparison presets `baseline_v1`, `baseline_v2`, and `baseline_v3` all use the **same V3-style training protocol**:

- deterministic 90/10 train/validation split (seed 42);
- training-only resize 286 → random crop 256 → random horizontal flip;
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

Cycle MAE and edge-magnitude retention are evaluated on up to 704 held-out photos (subject to the configured evaluation limit and available validation data). FID uses the held-out Monet set as its reference distribution, which contains approximately 30 images.

These metrics do not measure Monet-style realism or artistic quality. Use fixed-input visual comparisons and report artifacts, colour coherence, and style strength separately.

## Results and provenance

The original `history v1.csv`, `history v2.csv`, and `history v3.csv` files are retained under `historical_results/`. They document previous runs and should not be overwritten by retraining. The previous runs used different training protocols, so do not claim they form a perfectly controlled comparison.

Controlled V1/V2 histories and validation manifests are stored under `results/controlled_histories/` so the training plots and split provenance can be inspected without distributing model checkpoints.

Training-curve plots are stored under `outputs/plots/`. Selected evaluation summaries and visual comparison artifacts are stored under `outputs/` where included in the repository. Dataset files and model checkpoints are not distributed; train your own checkpoints using the commands above.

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

Identity and structure loss experiment modes are present in the trainer, but this package does not claim they were trained. They must be run as separate controlled experiments before being reported as results.

## Reproducibility and limitations

- Seeds are set for Python, NumPy, and PyTorch. Exact bit-for-bit results are not guaranteed across different hardware, drivers, CUDA builds, or library versions.
- A single seed does not establish statistical significance. Repeat comparisons with multiple seeds when resources permit.
- Cycle MAE measures reconstruction, not artistic quality.
- Edge similarity is coarse gradient-magnitude retention, not semantic object preservation.
- FID is exploratory with the small Monet validation reference set.
