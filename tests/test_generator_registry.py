import torch
from models.generator_registry import build_generator, generator_architecture_note

def test_all_generator_versions_preserve_image_shape():
    x = torch.randn(1, 3, 256, 256)
    for version in ("v1", "v2", "v3"):
        model = build_generator(version, base_channels=8, residual_blocks=2)
        model.eval()
        with torch.inference_mode():
            y = model(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()

def test_v2_v3_architecture_note_is_explicit():
    assert "same generator topology" in generator_architecture_note("v3")
