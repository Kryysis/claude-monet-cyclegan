import torch
from torch import nn
import torch.nn.functional as F

class SobelStructureLoss(nn.Module):
    """Low-resolution grayscale gradient-magnitude consistency.

    It preserves coarse boundaries, not exact painterly texture. The Sobel kernels
    are fixed buffers (not trainable) and gradients flow only through the generated image.
    """
    def __init__(self, downsample=4):
        super().__init__()
        self.downsample = int(downsample)
        sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
        sy = sx.t().contiguous()
        self.register_buffer("sobel_x", sx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sy.view(1, 1, 3, 3))

    @staticmethod
    def grayscale(x):
        # Inputs are RGB in [-1,1]; luminance weights are channel-order aware.
        return (0.299*x[:, 0:1] + 0.587*x[:, 1:2] + 0.114*x[:, 2:3])

    def edge_magnitude(self, x):
        x = self.grayscale(x.float())
        if self.downsample > 1:
            x = F.avg_pool2d(x, kernel_size=self.downsample, stride=self.downsample)
        gx = F.conv2d(x, self.sobel_x.to(dtype=x.dtype), padding=1)
        gy = F.conv2d(x, self.sobel_y.to(dtype=x.dtype), padding=1)
        return torch.sqrt(gx.square() + gy.square() + 1e-8)

    def forward(self, generated, source):
        if generated.shape != source.shape:
            raise ValueError(f"Structure loss expects equal shapes, got {generated.shape} and {source.shape}")
        return F.l1_loss(self.edge_magnitude(generated), self.edge_magnitude(source).detach())

class CycleGANLosses:
    """Named loss helpers; LSGAN uses raw PatchGAN logits (no sigmoid)."""
    def __init__(self, device, structure_downsample=4):
        self.adversarial = nn.MSELoss()
        self.reconstruction = nn.L1Loss()
        self.structure = SobelStructureLoss(structure_downsample).to(device)

    def generator_adversarial(self, prediction):
        return self.adversarial(prediction, torch.ones_like(prediction))

    def discriminator(self, prediction_real, prediction_fake):
        real = self.adversarial(prediction_real, torch.ones_like(prediction_real))
        fake = self.adversarial(prediction_fake, torch.zeros_like(prediction_fake))
        return 0.5 * (real + fake)
