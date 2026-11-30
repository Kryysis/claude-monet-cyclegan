import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.cyclegan import CycleGAN
from training.checkpoint import safe_torch_load
from models.generator_registry import checkpoint_architecture_matches

CHECKPOINT = Path("checkpoints/baseline_v2/latest.pt")
INPUT = Path("outputs/baseline_v2/epoch_020/photo_03_input.png")
OUTPUT = Path("diagnostic_output.png")


def load_models(checkpoint_path, device):
    """Load the correct CycleGAN architecture from checkpoint metadata."""

    ck = safe_torch_load(checkpoint_path, device)
    print("Checkpoint keys:", list(ck.keys()))

    if "models" in ck:
        if not checkpoint_architecture_matches(ck):
            raise ValueError(
                f"Architecture mismatch: {ck.get('architecture')!r}; "
                f"generator version: {ck.get('generator_version')!r}"
            )

        generator_version = ck.get("generator_version", "v2")
        models = CycleGAN.build(
            device,
            generator_version=generator_version
        )
        models.load_state_dict(ck["models"], strict=True)

        print("Loaded current checkpoint.")
        print("Generator version:", generator_version)
        print("Architecture:", ck.get("architecture"))

    elif all(k in ck for k in ("Hope", "Mark", "Malice", "Havoc")):
        # Historical checkpoints use the V2 generator architecture.
        models = CycleGAN.build(device, generator_version="v2")
        models.G_photo_to_monet.load_state_dict(ck["Hope"], strict=True)
        models.G_monet_to_photo.load_state_dict(ck["Mark"], strict=True)
        models.D_monet.load_state_dict(ck["Malice"], strict=True)
        models.D_photo.load_state_dict(ck["Havoc"], strict=True)

        print("Loaded legacy V2 checkpoint.")

    else:
        raise ValueError("Unrecognized checkpoint format.")

    return models, ck


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not INPUT.exists():
        raise FileNotFoundError(f"Input image not found: {INPUT}")

    models, ck = load_models(CHECKPOINT, device)

    # Load and preprocess the input exactly as generate.py does.
    with Image.open(INPUT) as im:
        im = im.convert("RGB").resize(
            (256, 256),
            Image.Resampling.BICUBIC
        )
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0

    x = (
        torch.from_numpy(arr)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )

    models.G_photo_to_monet.eval()

    with torch.inference_mode():
        raw = models.G_photo_to_monet(x)[0].float().cpu()

    print("\n--- RAW GENERATOR OUTPUT ---")
    print("Shape:", tuple(raw.shape))
    print("Minimum:", raw.min().item())
    print("Maximum:", raw.max().item())
    print("Mean:", raw.mean().item())
    print("Standard deviation:", raw.std().item())

    finite = torch.isfinite(raw)
    print("NaN/Inf values:", (~finite).sum().item())

    print("\n--- VALUE DISTRIBUTION ---")

    if finite.all():
        quantiles = torch.quantile(
            raw.flatten(),
            torch.tensor(
                [0.00, 0.01, 0.05, 0.50, 0.95, 0.99, 1.00]
            )
        )
        print("Percentiles:", quantiles.tolist())

        print(
            "Below -1:",
            (raw < -1).float().mean().item() * 100,
            "%"
        )
        print(
            "Above +1:",
            (raw > 1).float().mean().item() * 100,
            "%"
        )

        # All RGB channels below -0.85 means near-black.
        black_fraction = (
            (raw < -0.85).all(dim=0).float().mean().item()
        )
        print("Near-black pixels:", black_fraction * 100, "%")

    else:
        print("Skipping distribution statistics due to NaN/Inf values.")

    # Save a safe diagnostic image using the same conversion
    # and clamping procedure as generate.py.
    safe = torch.nan_to_num(
        raw,
        nan=0.0,
        posinf=1.0,
        neginf=-1.0
    )

    image = safe.clamp(-1, 1)
    image = ((image + 1) * 127.5).round().byte()
    image = image.permute(1, 2, 0).numpy()

    Image.fromarray(image).save(OUTPUT)

    print("\nDiagnostic image saved:", OUTPUT.resolve())


if __name__ == "__main__":
    main()