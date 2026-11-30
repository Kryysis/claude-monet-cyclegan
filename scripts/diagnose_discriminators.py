import sys
from pathlib import Path

import torch
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.cyclegan import CycleGAN
from training.checkpoint import safe_torch_load
from models.generator_registry import checkpoint_architecture_matches


CHECKPOINT = Path("checkpoints/baseline_v2/latest.pt")

MONET_INPUT = Path(
    "outputs/baseline_v2/epoch_020/monet_00_input.png"
)

PHOTO_INPUT = Path(
    "outputs/baseline_v2/epoch_020/photo_00_input.png"
)


def load_image(path, device):
    with Image.open(path) as im:
        im = im.convert("RGB").resize(
            (256, 256), Image.Resampling.BICUBIC
        )
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0

    return (
        torch.from_numpy(arr)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )


def report(name, values):
    print(f"\n{name}")
    print("Mean:", values.mean().item())
    print("Min:", values.min().item())
    print("Max:", values.max().item())
    print("Std:", values.std().item())


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    ck = safe_torch_load(CHECKPOINT, device)

    if "models" not in ck or not checkpoint_architecture_matches(ck):
        raise ValueError(
            f"Incompatible checkpoint: architecture={ck.get('architecture')}, "
            f"generator_version={ck.get('generator_version')}"
        )

    generator_version = ck.get("generator_version", "v2")
    models = CycleGAN.build(device, generator_version=generator_version)
    models.load_state_dict(ck["models"], strict=True)

    print("Generator version:", generator_version)
    print("Architecture:", ck.get("architecture"))

    models.G_photo_to_monet.eval()
    models.G_monet_to_photo.eval()
    models.D_monet.eval()
    models.D_photo.eval()
    
    monet = load_image(MONET_INPUT, device)
    photo = load_image(PHOTO_INPUT, device)

    with torch.inference_mode():
        fake_monet = models.G_photo_to_monet(photo)
        fake_photo = models.G_monet_to_photo(monet)

        real_monet_score = models.D_monet(monet)
        fake_monet_score = models.D_monet(fake_monet)

        real_photo_score = models.D_photo(photo)
        fake_photo_score = models.D_photo(fake_photo)

    print("\n========== MONET DISCRIMINATOR ==========")
    report("Real Monet predictions", real_monet_score)
    report("Generated Monet predictions", fake_monet_score)

    print("\n========== PHOTO DISCRIMINATOR ==========")
    report("Real Photo predictions", real_photo_score)
    report("Generated Photo predictions", fake_photo_score)


if __name__ == "__main__":
    main()