import torch
import torch.nn.functional as F
from losses.objectives import SobelStructureLoss

def edge_similarity(generated, source, downsample=4):
    """1/(1+MAE) over coarse Sobel magnitudes; descriptive, not perceptual quality."""
    metric=SobelStructureLoss(downsample).to(generated.device)
    error=F.l1_loss(metric.edge_magnitude(generated),metric.edge_magnitude(source)).item()
    return {"edge_magnitude_mae":error,"edge_similarity_1_over_1_plus_mae":1.0/(1.0+error)}

def cycle_mae(reconstruction, original):
    return float(F.l1_loss(reconstruction,original).item())
