from pathlib import Path
import os, random, pickle
import numpy as np
import torch


def capture_rng_state(loader_generators=None):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generators": {k: v.get_state() for k, v in (loader_generators or {}).items()},
    }
    return state


def restore_rng_state(state, loader_generators=None):
    if not state: return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    for key, generator in (loader_generators or {}).items():
        if key in state.get("loader_generators", {}):
            generator.set_state(state["loader_generators"][key])


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def safe_torch_load(path, map_location="cpu"):
    # Checkpoints are user-owned local artifacts. Explicit weights_only=False is
    # needed for Python/NumPy RNG state tuples in full resume checkpoints.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.0 compatibility
        return torch.load(path, map_location=map_location)


def load_legacy_v2_checkpoint(path, models, map_location="cpu"):
    """Load the user's original notebook checkpoint without optimizer state.

    The architecture names and parameter layouts are intentionally preserved.
    Legacy file is expected to contain Hope/Mark/Malice/Havoc state dictionaries.
    """
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # PyTorch versions before weights_only existed
        ckpt = torch.load(path, map_location=map_location)
    except pickle.UnpicklingError:
        # A full checkpoint from this project contains Python/NumPy RNG state.
        # It is a trusted local artifact, so use the explicit full-checkpoint loader.
        ckpt = safe_torch_load(path, map_location=map_location)
    expected = {"Hope", "Mark", "Malice", "Havoc"}
    missing = expected.difference(ckpt)
    if missing:
        raise KeyError(f"Not a recognized V2 baseline checkpoint; missing keys: {sorted(missing)}")
    if ckpt.get("architecture") not in (None, "baseline_cyclegan_v2_resize_convolution"):
        raise ValueError(f"Unexpected legacy architecture tag: {ckpt.get('architecture')}")
    models.G_photo_to_monet.load_state_dict(ckpt["Hope"], strict=True)
    models.G_monet_to_photo.load_state_dict(ckpt["Mark"], strict=True)
    models.D_monet.load_state_dict(ckpt["Malice"], strict=True)
    models.D_photo.load_state_dict(ckpt["Havoc"], strict=True)
    return int(ckpt.get("epoch", 0)), ckpt.get("history", [])
