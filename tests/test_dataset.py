from PIL import Image
import numpy as np
import pytest
from data.dataset import ImageFolderDataset

def test_sorted_paths_and_normalization(tmp_path):
    for name, value in [('b.jpg',200),('a.jpg',20)]:
        Image.fromarray(np.full((256,256,3),value,dtype=np.uint8)).save(tmp_path/name)
    ds=ImageFolderDataset(tmp_path)
    assert [p.name for p in ds.image_paths]==['a.jpg','b.jpg']
    x=ds[0]
    assert x.shape==(3,256,256)
    assert -1.0 <= float(x.min()) <= float(x.max()) <= 1.0

def test_wrong_size_fails_before_training(tmp_path):
    Image.fromarray(np.zeros((128,128,3),dtype=np.uint8)).save(tmp_path/'bad.png')
    with pytest.raises(ValueError,match='expected'):
        ImageFolderDataset(tmp_path)


def test_deterministic_split_is_disjoint_and_reproducible():
    from data.dataset import deterministic_split_indices
    train_a, val_a = deterministic_split_indices(300, 0.1, 42)
    train_b, val_b = deterministic_split_indices(300, 0.1, 42)
    assert train_a == train_b
    assert val_a == val_b
    assert len(val_a) == 30
    assert set(train_a).isdisjoint(val_a)
    assert sorted(train_a + val_a) == list(range(300))


def test_training_augmentation_preserves_tensor_shape_and_range(tmp_path):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[:, :128] = 255
    Image.fromarray(image).save(tmp_path / "sample.png")
    ds = ImageFolderDataset(tmp_path, augment=True, resize_size=286)
    x = ds[0]
    assert x.shape == (3, 256, 256)
    assert float(x.min()) >= -1.0 and float(x.max()) <= 1.0


def test_v3_loaders_exclude_held_out_files_and_augment_only_training(tmp_path):
    from data.dataset import build_unpaired_loaders
    for domain, count in (("monet", 10), ("photo", 12)):
        folder = tmp_path / domain
        folder.mkdir()
        for i in range(count):
            Image.fromarray(np.full((256, 256, 3), i * 10, dtype=np.uint8)).save(folder / f"{i:03d}.jpg")
    monet, photo, monet_loader, photo_loader, generators, split = build_unpaired_loaders(
        tmp_path, validation_fraction=0.2, augment=True, seed=7
    )
    assert len(monet_loader.dataset) == 8
    assert len(photo_loader.dataset) == 10
    assert len(split["monet_validation_indices"]) == 2
    assert len(split["photo_validation_indices"]) == 2
    assert set(split["monet_train_indices"]).isdisjoint(split["monet_validation_indices"])
    # The full reference datasets are unaugmented; only the Subset's training
    # backing datasets apply random crop/flip.
    assert monet.augment is False and photo.augment is False
    assert monet_loader.dataset.dataset.augment is True
