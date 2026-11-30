"""Versioned generator factory for reproducible CycleGAN experiments."""

from .generator_v1 import Generator as GeneratorV1
from .generator_v2 import Generator as GeneratorV2
from .generator_v3 import Generator as GeneratorV3

GENERATOR_REGISTRY = {
    "v1": GeneratorV1,
    "v2": GeneratorV2,
    "v3": GeneratorV3,
}

# V2 and V3 share the same generator topology.
ARCHITECTURE_IDS = {
    "v1": "cyclegan_resnet9_resizeconv_v1",
    "v2": "cyclegan_resnet9_resizeconv_v2",
    "v3": "cyclegan_resnet9_resizeconv_v2",
}

# Identifier used by older consolidated-project checkpoints.
LEGACY_ARCHITECTURE_ID = "cyclegan_resnet9_resizeconv_v2"


def build_generator(version="v3", **kwargs):
    key = str(version).lower()
    if key not in GENERATOR_REGISTRY:
        raise ValueError(
            f"Unknown generator version {version!r}; choose v1, v2, or v3"
        )
    return GENERATOR_REGISTRY[key](**kwargs)


def generator_architecture_id(version):
    key = str(version).lower()
    if key not in ARCHITECTURE_IDS:
        raise ValueError(f"Unknown generator version {version!r}")
    return ARCHITECTURE_IDS[key]


def checkpoint_architecture_matches(checkpoint):
    """Accept corrected identifiers and older checkpoints with the legacy label."""
    version = str(checkpoint.get("generator_version", "v2")).lower()

    if version not in ARCHITECTURE_IDS:
        return False

    architecture = checkpoint.get("architecture")

    return architecture in {
        ARCHITECTURE_IDS[version],
        LEGACY_ARCHITECTURE_ID,
    }


def generator_architecture_note(version):
    if str(version).lower() == "v1":
        return (
            "V1: three downsampling stages, nine residual blocks, "
            "three upsampling stages."
        )
    if str(version).lower() in {"v2", "v3"}:
        return (
            "V2/V3: two downsampling stages, nine residual blocks, "
            "two upsampling stages. V3 has the same generator topology "
            "as V2; differences are in its training protocol."
        )
    raise ValueError(f"Unknown generator version {version!r}")