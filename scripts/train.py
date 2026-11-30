import argparse, random
from pathlib import Path
import numpy as np
import torch

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))

from config import TrainConfig, DEFAULT_DATA_ROOT, DEFAULT_CHECKPOINT_ROOT, DEFAULT_OUTPUT_ROOT
from models.generator_registry import (
    generator_architecture_id,
    checkpoint_architecture_matches,
)
from data.dataset import build_unpaired_loaders
from models.cyclegan import CycleGAN
from training.trainer import CycleGANTrainer
from training.checkpoint import load_legacy_v2_checkpoint
from training.sampling import save_fixed_samples


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms can be slower and some CUDA ops may not support them.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description="Train a controlled CycleGAN experiment")
    parser.add_argument(
    '--experiment',
    choices=['baseline_v1', 'baseline_v2', 'baseline_v3', 'baseline', 'identity', 'structure'],
    required=True
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--checkpoint-root', type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument('--model-version', choices=['v1','v2','v3'], default='v3', help='Generator architecture version')
    parser.add_argument('--epochs', type=int, default=40, help='Total epochs (use the same value for all model versions in a controlled comparison)')
    parser.add_argument('--seed', type=int, default=42)
    init_group = parser.add_mutually_exclusive_group()
    init_group.add_argument('--resume', type=Path, default=None, help='Resume a full checkpoint of this same experiment')
    init_group.add_argument('--init-from', type=Path, default=None, help='Initialize weights from legacy V2 or this project checkpoint; optimizer state is reset')
    parser.add_argument('--lambda-identity', type=float, default=5.0)
    parser.add_argument('--lambda-structure', type=float, default=0.5)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--allow-resize', action='store_true', help='Resize non-256 images instead of rejecting them')
    args = parser.parse_args()

    is_controlled = args.experiment in {'baseline_v1','baseline_v2','baseline_v3'}
    if is_controlled and args.init_from is not None:
        parser.error("Controlled model comparisons must start from fresh initialization; do not use --init-from")
    planned_epochs = args.epochs
    cfg = TrainConfig(epochs=planned_epochs, seed=args.seed, lambda_identity=args.lambda_identity,
                      lambda_structure=args.lambda_structure, amp=not args.no_amp,
                      validation_fraction=0.1 if is_controlled else 0.0,
                      augmentation=is_controlled, augmentation_resize=286,
                      replay_buffer_size=50 if is_controlled else 0)
    cfg.validate(); seed_everything(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    architecture = generator_architecture_id(args.model_version)
    print(
        f"Device: {device}; architecture: {architecture}; "
        f"generator: {args.model_version}; experiment: {args.experiment}"
    )
    monet_ds, photo_ds, monet_loader, photo_loader, loader_gens, split = build_unpaired_loaders(
        args.data_root, cfg.image_size, cfg.batch_size, cfg.num_workers, cfg.seed,
        strict_size=not args.allow_resize, validation_fraction=cfg.validation_fraction,
        augment=cfg.augmentation, resize_size=cfg.augmentation_resize)
    print(f"Dataset verified: {len(monet_ds)} Monet, {len(photo_ds)} photos")
    if is_controlled:
        print(f"Held-out validation: {len(split['monet_validation_indices'])} Monet, {len(split['photo_validation_indices'])} photos")
        print("Training augmentation: resize 286 -> random crop 256 -> random horizontal flip")
        print("Discriminator replay pools: 50 generated images per domain")
    print(f"Steps per epoch: {len(monet_loader)} (Monet domain controls epoch length; photo samples independently)")

    models = CycleGAN.build(device, generator_version=args.model_version)
    experiment_dir = args.checkpoint_root / args.experiment
    existing_checkpoint = experiment_dir / 'latest.pt'
    if existing_checkpoint.exists() and not args.resume:
        raise FileExistsError(
            f"{existing_checkpoint} already exists. Use --resume to continue that run, or choose a new --checkpoint-root to start a separate experiment."
        )
    trainer = CycleGANTrainer(models, cfg, args.experiment, device, experiment_dir, loader_gens, generator_version=args.model_version)
    start_epoch = 1
    if args.resume:
        start_epoch = trainer.resume(args.resume)
        print(f"Resuming {args.experiment} at epoch {start_epoch}")
    elif args.init_from:
        # Legacy state-dict compatibility is strict; no silent partial loads.
        try:
            legacy_epoch, _ = load_legacy_v2_checkpoint(args.init_from, models, map_location=device)
            print(f"Loaded legacy V2 model weights from epoch {legacy_epoch}; optimizer states reset for controlled fine-tuning.")
        except (KeyError, ValueError):
            ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
            if not checkpoint_architecture_matches(ckpt) or 'models' not in ckpt:
                raise ValueError("Incompatible project checkpoint")
            models.load_state_dict(ckpt['models'], strict=True)
            print(f"Loaded project checkpoint weights from epoch {ckpt.get('epoch')}; optimizer states reset.")

    # V3 samples only from the held-out split. Legacy experiment modes retain
    # their historical all-training-folder sample behavior for reproducibility.
    if is_controlled:
        photo_candidates = split["photo_validation_indices"]
        monet_candidates = split["monet_validation_indices"]
        n = min(cfg.sample_count, len(photo_candidates), len(monet_candidates))
        photo_indices = photo_candidates[:n]
        monet_indices = monet_candidates[:n]
    else:
        n = min(cfg.sample_count, len(photo_ds), len(monet_ds))
        validation_rng = np.random.default_rng(cfg.seed + 10_000)
        photo_indices = sorted(validation_rng.choice(len(photo_ds), size=n, replace=False).tolist())
        monet_indices = sorted(validation_rng.choice(len(monet_ds), size=n, replace=False).tolist())
    photo_samples = [photo_ds[i] for i in photo_indices]
    monet_samples = [monet_ds[i] for i in monet_indices]
    val_manifest = experiment_dir / 'validation_manifest.txt'
    val_manifest.parent.mkdir(parents=True, exist_ok=True)
    if is_controlled:
        manifest_lines = [
            f"Held-out split: {len(split['monet_validation_indices'])} Monet, {len(split['photo_validation_indices'])} photos",
            "These files are excluded from training updates.",
            "",
            "All held-out photo files:",
            *[f"photo: {photo_ds.image_paths[i].name}" for i in split["photo_validation_indices"]],
            "",
            "All held-out Monet files:",
            *[f"monet: {monet_ds.image_paths[i].name}" for i in split["monet_validation_indices"]],
            "",
            "Fixed visual examples saved each epoch:",
            *[f"photo_sample: {photo_ds.image_paths[i].name}" for i in photo_indices],
            *[f"monet_sample: {monet_ds.image_paths[i].name}" for i in monet_indices],
        ]
    else:
        manifest_lines = ["Fixed visual samples; legacy mode does not reserve a held-out split:"] + [f"photo: {photo_ds.image_paths[i].name}" for i in photo_indices] + [f"monet: {monet_ds.image_paths[i].name}" for i in monet_indices]
    val_manifest.write_text('\n'.join(manifest_lines), encoding='utf-8')
    sample_dir = args.output_root / args.experiment
    def save_epoch_samples(epoch):
        save_fixed_samples(models, photo_samples, monet_samples, sample_dir, epoch, device)
    history = trainer.fit(monet_loader, photo_loader, start_epoch=start_epoch, epochs=planned_epochs, on_epoch_end=save_epoch_samples)
    saved = sample_dir / f'epoch_{trainer.epoch:03d}'
    print(f"Final checkpoint: {experiment_dir / 'latest.pt'}")
    print(f"Final samples: {saved}")
    print(f"History: {experiment_dir / 'history.csv'}")

if __name__ == '__main__': main()
