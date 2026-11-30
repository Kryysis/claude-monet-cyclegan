from dataclasses import dataclass
from .generator_registry import build_generator
from .discriminator import Discriminator

@dataclass
class CycleGAN:
    G_photo_to_monet: object
    G_monet_to_photo: object
    D_monet: object
    D_photo: object

    @classmethod
    def build(cls, device, base_channels=64, residual_blocks=9, generator_version="v3"):
        make = lambda: build_generator(
            generator_version, base_channels=base_channels, residual_blocks=residual_blocks
        ).to(device)
        return cls(
            make(), make(),
            Discriminator(base_channels=base_channels).to(device),
            Discriminator(base_channels=base_channels).to(device),
        )

    def state_dict(self):
        return {
            "G_photo_to_monet": self.G_photo_to_monet.state_dict(),
            "G_monet_to_photo": self.G_monet_to_photo.state_dict(),
            "D_monet": self.D_monet.state_dict(),
            "D_photo": self.D_photo.state_dict(),
        }

    def load_state_dict(self, state, strict=True):
        self.G_photo_to_monet.load_state_dict(state["G_photo_to_monet"], strict=strict)
        self.G_monet_to_photo.load_state_dict(state["G_monet_to_photo"], strict=strict)
        self.D_monet.load_state_dict(state["D_monet"], strict=strict)
        self.D_photo.load_state_dict(state["D_photo"], strict=strict)
