from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader, Subset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ImageFolderDataset(Dataset):
    """Loads sorted RGB images and returns tensors in [-1, 1]."""

    def __init__(self, image_dir, image_size=256, strict_size=True, augment=False, resize_size=286):
        self.image_dir = Path(image_dir)
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        self.image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise RuntimeError(
                f"No supported images found in {self.image_dir}. Supported: {sorted(IMAGE_EXTENSIONS)}"
            )
        self.image_size = int(image_size)
        self.strict_size = bool(strict_size)
        self.augment = bool(augment)
        self.resize_size = max(int(resize_size), self.image_size)
        if self.augment and self.resize_size <= self.image_size:
            raise ValueError("resize_size must be larger than image_size when augmentation is enabled")

        # Verify every file before training starts.
        for path in self.image_paths:
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    if self.strict_size and image.size != (self.image_size, self.image_size):
                        raise ValueError(
                            f"{path.name} has size {image.size}, expected {(self.image_size, self.image_size)}"
                        )
            except (UnidentifiedImageError, OSError) as exc:
                raise ValueError(f"Unreadable image {path}: {exc}") from exc

    def __len__(self):
        return len(self.image_paths)

    def _augment_image(self, image):
        # CycleGAN-style training augmentation: resize -> random crop -> random flip.
        image = image.resize((self.resize_size, self.resize_size), Image.Resampling.BICUBIC)
        max_offset = self.resize_size - self.image_size
        left = random.randint(0, max_offset)
        top = random.randint(0, max_offset)
        image = image.crop((left, top, left + self.image_size, top + self.image_size))
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        return image

    def __getitem__(self, index):
        path = self.image_paths[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (self.image_size, self.image_size):
                if self.strict_size:
                    raise ValueError(f"Unexpected image size at read time: {path} -> {image.size}")
                image = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            if self.augment:
                image = self._augment_image(image)
            array = np.asarray(image, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
            return tensor.mul(2.0).sub(1.0)


def deterministic_split_indices(length, validation_fraction=0.1, seed=42):
    if length < 2:
        raise ValueError("At least two images are required to create a train/validation split")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    n_validation = max(1, int(round(length * validation_fraction)))
    n_validation = min(n_validation, length - 1)
    indices = np.random.default_rng(seed).permutation(length).tolist()
    validation = sorted(indices[:n_validation])
    training = sorted(indices[n_validation:])
    return training, validation


def build_unpaired_loaders(
    data_root, image_size=256, batch_size=1, num_workers=0, seed=42,
    strict_size=True, validation_fraction=0.1, augment=False, resize_size=286,
):
    """Build independent unpaired loaders; validation indices are held out deterministically."""
    root = Path(data_root)
    monet = ImageFolderDataset(root / "monet", image_size, strict_size, augment=False)
    photo = ImageFolderDataset(root / "photo", image_size, strict_size, augment=False)
    if len(monet) < 2 or len(photo) < 2:
        raise RuntimeError("Both domains need at least two images for meaningful training.")

    if validation_fraction == 0:
        monet_train_idx, monet_val_idx = list(range(len(monet))), []
        photo_train_idx, photo_val_idx = list(range(len(photo))), []
    else:
        monet_train_idx, monet_val_idx = deterministic_split_indices(
            len(monet), validation_fraction, seed
        )
        photo_train_idx, photo_val_idx = deterministic_split_indices(
            len(photo), validation_fraction, seed + 1
        )

    if augment:
        monet_aug = ImageFolderDataset(root / "monet", image_size, strict_size, augment=True, resize_size=resize_size)
        photo_aug = ImageFolderDataset(root / "photo", image_size, strict_size, augment=True, resize_size=resize_size)
        monet_train = Subset(monet_aug, monet_train_idx)
        photo_train = Subset(photo_aug, photo_train_idx)
    else:
        monet_train = Subset(monet, monet_train_idx)
        photo_train = Subset(photo, photo_train_idx)

    g_monet = torch.Generator().manual_seed(seed)
    g_photo = torch.Generator().manual_seed(seed + 1)
    common = dict(
        batch_size=batch_size, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(), drop_last=False,
    )
    monet_loader = DataLoader(monet_train, shuffle=True, generator=g_monet, **common)
    photo_loader = DataLoader(photo_train, shuffle=True, generator=g_photo, **common)
    split = {
        "monet_train_indices": monet_train_idx,
        "monet_validation_indices": monet_val_idx,
        "photo_train_indices": photo_train_idx,
        "photo_validation_indices": photo_val_idx,
    }
    return monet, photo, monet_loader, photo_loader, {"monet": g_monet, "photo": g_photo}, split
