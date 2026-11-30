import torch
from models.generator_registry import build_generator

device = torch.device("cuda")
x = torch.randn(1, 3, 256, 256, device=device)

for version in ["v1", "v2", "v3"]:
    print(f"\nTesting {version.upper()}...")

    model = build_generator(version).to(device)
    model.eval()

    with torch.inference_mode():
        y = model(x)

    print("Input:", tuple(x.shape))
    print("Output:", tuple(y.shape))
    print("Device:", y.device)
    print("Finite:", torch.isfinite(y).all().item())
    print("Range:", y.min().item(), y.max().item())

    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    del model, y
    torch.cuda.empty_cache()

print("\nALL GPU SMOKE TESTS PASSED")
print("GPU:", torch.cuda.get_device_name(0))