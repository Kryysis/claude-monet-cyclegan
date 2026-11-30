"""Optional standard Inception-FID evaluation (requires torchmetrics[image])."""
import torch


def compute_monet_fid(models, monet_dataset, photo_dataset, device, limit=300, batch_size=4, monet_indices=None, photo_indices=None):
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as exc:
        raise RuntimeError(
            "FID requires the optional dependency: pip install 'torchmetrics[image]'"
        ) from exc

    monet_indices = list(range(len(monet_dataset))) if monet_indices is None else list(monet_indices)
    photo_indices = list(range(len(photo_dataset))) if photo_indices is None else list(photo_indices)
    n = min(int(limit), len(monet_indices), len(photo_indices))
    if n < 2:
        raise ValueError("FID requires at least two real and generated images.")

    metric = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    was_training = models.G_photo_to_monet.training
    models.G_photo_to_monet.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            real = torch.stack([monet_dataset[monet_indices[i]] for i in range(start, stop)]).to(device)
            photos = torch.stack([photo_dataset[photo_indices[i]] for i in range(start, stop)]).to(device)
            generated = models.G_photo_to_monet(photos)
            # TorchMetrics with normalize=True expects float images in [0,1].
            metric.update(((real.float() + 1.0) / 2.0).clamp(0, 1), real=True)
            metric.update(((generated.float() + 1.0) / 2.0).clamp(0, 1), real=False)
    models.G_photo_to_monet.train(was_training)
    return {"fid": float(metric.compute().item()), "sample_count_per_domain": n,
            "feature_extractor": "InceptionV3 pool3 (2048 dimensions)",
            "note": "FID is sensitive to sample count and preprocessing; compare runs using identical files and settings."}
