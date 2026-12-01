from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parents[1]

V1_PATH = ROOT / "results/controlled_histories/controlled_v1_history.csv"
V2_PATH = ROOT / "results/controlled_histories/controlled_v2_history.csv"

OUTPUT_DIR = ROOT / "outputs/plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load histories
v1 = pd.read_csv(V1_PATH)
v2 = pd.read_csv(V2_PATH)

# Verify epoch coverage
assert len(v1) == 40 and len(v2) == 40
assert v1["epoch"].tolist() == v2["epoch"].tolist()

# Metrics to visualize
metrics = {
    "generator": "Generator Loss",
    "cycle": "Total Cycle Loss",
    "cycle_photo": "Photo Cycle Loss",
    "cycle_monet": "Monet Cycle Loss",
    "g_adv_photo_to_monet": "Photo-to-Monet Adversarial Loss",
    "g_adv_monet_to_photo": "Monet-to-Photo Adversarial Loss",
    "d_monet": "Monet Discriminator Loss",
    "d_photo": "Photo Discriminator Loss",
    "lr_generator": "Generator Learning Rate",
}

# Generate individual plots
for column, title in metrics.items():
    plt.figure(figsize=(9, 5))

    plt.plot(
        v1["epoch"], v1[column],
        label="V1", linewidth=2
    )

    plt.plot(
        v2["epoch"], v2[column],
        label="V2", linewidth=2
    )

    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.title(f"{title}: Controlled V1 vs V2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = f"{column}_comparison.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")

print("\nAll comparative plots generated.")
print(f"Output directory: {OUTPUT_DIR}")