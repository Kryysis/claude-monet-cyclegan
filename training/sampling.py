from pathlib import Path
import torch
from PIL import Image
import numpy as np

@torch.inference_mode()
def save_image(tensor, path):
    x = tensor.detach().float().cpu().clamp(-1, 1)
    x = ((x + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(x, mode="RGB").save(path)

@torch.inference_mode()
def save_fixed_samples(models, photo_tensors, monet_tensors, output_dir, epoch, device):
    output_dir = Path(output_dir) / f"epoch_{epoch:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    g_mode, f_mode = models.G_photo_to_monet.training, models.G_monet_to_photo.training
    models.G_photo_to_monet.eval(); models.G_monet_to_photo.eval()
    for i, photo in enumerate(photo_tensors):
        photo = photo.unsqueeze(0).to(device)
        fake = models.G_photo_to_monet(photo)
        rec = models.G_monet_to_photo(fake)
        save_image(photo[0], output_dir / f"photo_{i:02d}_input.png")
        save_image(fake[0], output_dir / f"photo_{i:02d}_to_monet.png")
        save_image(rec[0], output_dir / f"photo_{i:02d}_cycle.png")
    for i, monet in enumerate(monet_tensors):
        monet = monet.unsqueeze(0).to(device)
        fake = models.G_monet_to_photo(monet)
        rec = models.G_photo_to_monet(fake)
        save_image(monet[0], output_dir / f"monet_{i:02d}_input.png")
        save_image(fake[0], output_dir / f"monet_{i:02d}_to_photo.png")
        save_image(rec[0], output_dir / f"monet_{i:02d}_cycle.png")
    models.G_photo_to_monet.train(g_mode); models.G_monet_to_photo.train(f_mode)
    return output_dir
