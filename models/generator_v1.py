"""V1 generator: three downsampling and three upsampling stages."""
import torch
from torch import nn

class ResidualBlock(nn.Module):
    """Reflection-padded ResNet block; names match the supplied V2 baseline."""
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)

class Encoder(nn.Module):
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=1, padding=0),
            nn.InstanceNorm2d(base_channels), nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels*2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels*2), nn.ReLU(inplace=True),
            nn.Conv2d(base_channels*2, base_channels*4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels*4), nn.ReLU(inplace=True),
            nn.Conv2d(base_channels*4, base_channels*4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels*4), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.model(x)

class Decoder(nn.Module):
    def __init__(self, out_channels=3, base_channels=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels*4, base_channels*2, 3, 1, 0),
            nn.InstanceNorm2d(base_channels*2), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels*2, base_channels, 3, 1, 0),
            nn.InstanceNorm2d(base_channels), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_channels, out_channels, 7, 1, 0),
            nn.Tanh(),
        )
    def forward(self, x): return self.model(x)

class Generator(nn.Module):
    """ResNet generator. Defaults preserve state-dict keys/shapes of supplied V2."""
    def __init__(self, in_channels=3, out_channels=3, base_channels=64, residual_blocks=9):
        super().__init__()
        self.encoder = Encoder(in_channels, base_channels)
        self.residual_blocks = nn.Sequential(*[ResidualBlock(base_channels*4) for _ in range(residual_blocks)])
        self.decoder = Decoder(out_channels, base_channels)

    def forward(self, x):
        x = self.encoder(x)
        x = self.residual_blocks(x)
        return self.decoder(x)
