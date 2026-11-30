import torch
from losses.objectives import SobelStructureLoss

def test_structure_loss_zero_for_identical_images_and_has_gradient():
    loss_fn=SobelStructureLoss(downsample=4)
    x=torch.randn(1,3,64,64)
    assert loss_fn(x,x).item()==0.0
    y=(x+0.05*torch.randn_like(x)).requires_grad_(True)
    loss=loss_fn(y,x)
    loss.backward()
    assert torch.isfinite(loss)
    assert y.grad is not None and torch.isfinite(y.grad).all()
