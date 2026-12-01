import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image

from data.dataset import ImageFolderDataset, deterministic_split_indices
from models.cyclegan import CycleGAN
from training.checkpoint import safe_torch_load
from models.generator_registry import checkpoint_architecture_matches


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a visual comparison of controlled V1/V2 "
                    "and a historical V3 CycleGAN checkpoint."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "dataset",
        help="Dataset directory containing the photo/ folder."
    )
    parser.add_argument(
        "--v1-checkpoint",
        type=Path,
        required=True,
        help="Path to the controlled V1 checkpoint."
    )
    parser.add_argument(
        "--v2-checkpoint",
        type=Path,
        required=True,
        help="Path to the controlled V2 checkpoint."
    )
    parser.add_argument(
        "--historical-v3-checkpoint",
        type=Path,
        required=True,
        help="Path to the historical V3 checkpoint."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/comparisons",
        help="Directory for generated comparison images and manifest."
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=20,
        help="Number of held-out photos to compare (default: 20)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=43,
        help="Validation split seed (default: 43)."
    )

    args = parser.parse_args()

    if args.num_images < 1:
        parser.error("--num-images must be at least 1.")

    for name in (
        "v1_checkpoint",
        "v2_checkpoint",
        "historical_v3_checkpoint",
    ):
        path = getattr(args, name)
        if not path.is_file():
            parser.error(f"Checkpoint does not exist: {path}")

    if not (args.data_root / "photo").is_dir():
        parser.error(
            f"Photo dataset directory does not exist: "
            f"{args.data_root / 'photo'}"
        )

    return args


def load_generator(checkpoint_path, device):
    ck = safe_torch_load(checkpoint_path, map_location=device)

    if not checkpoint_architecture_matches(ck):
        raise ValueError(f"Incompatible checkpoint: {checkpoint_path}")

    version = ck.get("generator_version")

    if version is None:
        architecture = ck.get("architecture", "")

        if architecture == "cyclegan_resnet9_resizeconv_v2":
            version = "v2"
        elif architecture == "cyclegan_resnet9_resizeconv_v1":
            version = "v1"
        else:
            raise ValueError(
                f"Cannot infer generator version from checkpoint: "
                f"{architecture}"
            )

    models = CycleGAN.build(device, generator_version=version)
    models.load_state_dict(ck["models"], strict=True)

    generator = models.G_photo_to_monet
    generator.eval()

    print(f"Loaded architecture {version.upper()}: {checkpoint_path}")
    return generator


def tensor_to_image(tensor):
    image = tensor.detach().float().cpu().clamp(-1, 1)
    image = (image + 1) * 127.5
    return image.round().byte().permute(1, 2, 0).numpy()


def main():
    args = parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    photos = ImageFolderDataset(
        args.data_root / "photo",
        strict_size=True
    )

    _, validation_indices = deterministic_split_indices(
        len(photos), 0.1, args.seed
    )

    selected_indices = validation_indices[:args.num_images]

    if len(selected_indices) < args.num_images:
        raise ValueError(
            f"Requested {args.num_images} images, but only "
            f"{len(selected_indices)} held-out photos are available."
        )

    v1 = load_generator(args.v1_checkpoint, device)
    v2 = load_generator(args.v2_checkpoint, device)
    historical_v3 = load_generator(
        args.historical_v3_checkpoint, device
    )

    image_dir = args.output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    grid_rows = []

    labels = [
        "Original",
        "Controlled V1",
        "Controlled V2",
        "Historical V3"
    ]

    with torch.inference_mode():
        for position, index in enumerate(selected_indices, start=1):
            original = photos[index].unsqueeze(0).to(device)

            output_v1 = v1(original)
            output_v2 = v2(original)
            output_v3 = historical_v3(original)

            images = [
                tensor_to_image(original[0]),
                tensor_to_image(output_v1[0]),
                tensor_to_image(output_v2[0]),
                tensor_to_image(output_v3[0]),
            ]

            filename = photos.image_paths[index].name

            for label, image in zip(
                ["original", "v1", "v2", "historical_v3"],
                images
            ):
                Image.fromarray(image).save(
                    image_dir / f"{position:02d}_{label}.png"
                )

            rows.append({
                "position": position,
                "dataset_index": index,
                "filename": filename,
            })

            grid_rows.append(images)

            print(
                f"Generated {position}/{args.num_images}: {filename}"
            )

    fig, axes = plt.subplots(
        args.num_images,
        4,
        figsize=(16, args.num_images * 3.2),
        squeeze=False
    )

    for i, images in enumerate(grid_rows):
        for j, image in enumerate(images):
            axes[i, j].imshow(image)
            axes[i, j].axis("off")

            if i == 0:
                axes[i, j].set_title(labels[j])

    plt.tight_layout()

    grid_path = (
        args.output_dir /
        "controlled_v1_v2_historical_v3_grid.jpg"
    )

    plt.savefig(
        grid_path,
        dpi=150,
        bbox_inches="tight",
        pil_kwargs={"quality": 90, "optimize": True},
    )
    plt.close(fig)

    pd.DataFrame(rows).to_csv(
        args.output_dir / "comparison_manifest.csv",
        index=False
    )

    print("\nComparison complete.")
    print("Grid:", grid_path)
    print("Images:", image_dir)


if __name__ == "__main__":
    main()