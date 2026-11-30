import sys, torch
from pathlib import Path
import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(_ProjectPath(__file__).resolve().parents[1]))

from config import DEFAULT_DATA_ROOT
from models.cyclegan import CycleGAN

def main():
    print('Python:', sys.version)
    print('PyTorch:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = CycleGAN.build(device)
    x = torch.randn(1,3,256,256,device=device)
    with torch.inference_mode():
        y = models.G_photo_to_monet(x)
        d = models.D_monet(y)
    assert y.shape == x.shape, (x.shape,y.shape)
    assert d.shape == (1,1,30,30), d.shape
    assert torch.isfinite(y).all()
    print('Generator:', tuple(y.shape), 'range:', (float(y.min()),float(y.max())))
    print('Discriminator:', tuple(d.shape))
    print('Architecture smoke test: PASS (no optimizer updates performed)')
    print('Dataset root expected at:', DEFAULT_DATA_ROOT)

if __name__ == '__main__': main()
