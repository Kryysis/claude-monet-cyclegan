import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
import numpy as np
from models.cyclegan import CycleGAN
from training.checkpoint import safe_torch_load, load_legacy_v2_checkpoint
from models.generator_registry import checkpoint_architecture_matches

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,default=Path('translated.png')); a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=safe_torch_load(a.checkpoint,device)
    if checkpoint_architecture_matches(ck) and 'models' in ck:
        version=ck.get('generator_version','v2')
        models=CycleGAN.build(device,generator_version=version)
        models.load_state_dict(ck['models'],strict=True)
    else:
        models=CycleGAN.build(device,generator_version='v2')
        load_legacy_v2_checkpoint(a.checkpoint,models,device)
    with Image.open(a.input) as im: im=im.convert('RGB').resize((256,256),Image.Resampling.BICUBIC); arr=np.asarray(im,dtype=np.float32)/127.5-1
    x=torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).to(device)
    models.G_photo_to_monet.eval()
    with torch.inference_mode(): y=models.G_photo_to_monet(x)[0].float().cpu().clamp(-1,1)
    out=((y+1)*127.5).round().byte().permute(1,2,0).numpy(); a.output.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(out).save(a.output)
    print('Saved:',a.output)
if __name__=='__main__':main()
