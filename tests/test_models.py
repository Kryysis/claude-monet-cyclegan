import torch
from models.generator import Generator
from models.discriminator import Discriminator

def test_generator_and_discriminator_shapes():
    # Smaller widths/blocks keep CI quick; default architecture is separately smoke-tested.
    g=Generator(base_channels=8,residual_blocks=1)
    d=Discriminator(base_channels=8)
    x=torch.randn(1,3,64,64)
    with torch.inference_mode():
        y=g(x); pred=d(y)
    assert y.shape==x.shape
    assert pred.shape==(1,1,6,6)
    assert torch.isfinite(y).all()
