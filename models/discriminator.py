from torch import nn

class Discriminator(nn.Module):
    """70x70-style PatchGAN; default layout matches supplied V2 baseline."""
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        c = base_channels
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, c, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c*2, 4, 2, 1), nn.InstanceNorm2d(c*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c*2, c*4, 4, 2, 1), nn.InstanceNorm2d(c*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c*4, c*8, 4, 1, 1), nn.InstanceNorm2d(c*8), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c*8, 1, 4, 1, 1),
        )
    def forward(self, x): return self.model(x)
