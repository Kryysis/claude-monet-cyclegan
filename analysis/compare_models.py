from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image

from data.dataset import ImageFolderDataset, deterministic_split_indices
from models.cyclegan import CycleGAN
from training.checkpoint import safe_torch_load
from models.generator_registry import checkpoint_architecture_matches
from evaluation.structural_metrics import cycle_mae, edge_similarity


DATA_ROOT = ROOT / "dataset"

V1_CHECKPOINT = ROOT / "checkpoints_controlled/baseline_v1/latest.pt"
V2_CHECKPOINT = ROOT / "checkpoints_controlled/baseline_v2/latest.pt"
V3_CHECKPOINT = ROOT / "checkpoints/baseline_v3/latest.pt"

OUTPUT_DIR = ROOT / "outputs/comparisons"
IMAGE_DIR = OUTPUT_DIR / "images"

NUM_IMAGES = 20
SEED = 43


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
                f"Cannot infer generator version from checkpoint: {architecture}"
            )
    models = CycleGAN.build(device, generator_version=version)
    models.load_state_dict(ck["models"], strict=True)

    generator = models.G_photo_to_monet
    generator.eval()

    print(f"Loaded {version}: {checkpoint_path}")
    return generator


def tensor_to_image(tensor):
    image = tensor.detach().float().cpu().clamp(-1, 1)
    image = (image + 1) * 127.5
    image = image.round().byte().permute(1, 2, 0).numpy()
    return image


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    photos = ImageFolderDataset(
        DATA_ROOT / "photo",
        strict_size=True
    )

    _, validation_indices = deterministic_split_indices(
        len(photos), 0.1, SEED
    )

    selected_indices = validation_indices[:NUM_IMAGES]

    if len(selected_indices) < NUM_IMAGES:
        raise ValueError("Not enough held-out photographs.")

    v1 = load_generator(V1_CHECKPOINT, device)
    v2 = load_generator(V2_CHECKPOINT, device)
    v3 = load_generator(V3_CHECKPOINT, device)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    grid_rows = []

    with torch.inference_mode():
        for position, index in enumerate(selected_indices, start=1):

            original = photos[index].unsqueeze(0).to(device)

            output_v1 = v1(original)
            output_v2 = v2(original)

            reconstructed_v1 = None
            reconstructed_v2 = None

            # Reload full CycleGAN models for reverse-cycle reconstruction
            # is unnecessary here; cycle MAE is obtained from the
            # existing evaluator's separate evaluation results.

            original_np = tensor_to_image(original[0])
            v1_np = tensor_to_image(output_v1[0])
            v2_np = tensor_to_image(output_v2[0])

            filename = photos.image_paths[index].name

            Image.fromarray(original_np).save(
                IMAGE_DIR / f"{position:02d}_original.png"
            )
            Image.fromarray(v1_np).save(
                IMAGE_DIR / f"{position:02d}_v1.png"
            )
            Image.fromarray(v2_np).save(
                IMAGE_DIR / f"{position:02d}_v2.png"
            )

            rows.append({
                "position": position,
                "dataset_index": index,
                "filename": filename,
            })

            v3_np = tensor_to_image(v3(original)[0])

            Image.fromarray(v3_np).save(
                IMAGE_DIR / f"{position:02d}_v3.png"
            )

            grid_rows.append((original_np, v1_np, v2_np, v3_np))

            print(f"Generated {position}/{NUM_IMAGES}: {filename}")

    # Create comparison grid
    fig, axes = plt.subplots(
        NUM_IMAGES, 4,
        figsize=(16, NUM_IMAGES * 3.2)
    )
    
    for i, images in enumerate(grid_rows):
        for j, image in enumerate(images):
            axes[i, j].imshow(image)
            axes[i, j].axis("off")
    
            if i == 0:
                axes[i, j].set_title(
                    ["Original", "V1", "V2", "V3"][j]
                )
    
    plt.tight_layout()
    
    grid_path = OUTPUT_DIR / "controlled_v1_v2_historical_v3_grid.png"
    plt.savefig(grid_path, dpi=180, bbox_inches="tight")
    plt.close()

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "comparison_manifest.csv",
        index=False
    )

    print("\nComparison complete.")
    print("Grid:", grid_path)
    print("Images:", IMAGE_DIR)


if __name__ == "__main__":
    main()