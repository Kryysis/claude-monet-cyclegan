import argparse, json
from pathlib import Path
import torch
from data.dataset import ImageFolderDataset
from models.cyclegan import CycleGAN
from training.checkpoint import safe_torch_load, load_legacy_v2_checkpoint
from models.generator_registry import checkpoint_architecture_matches
from evaluation.structural_metrics import edge_similarity, cycle_mae
from data.dataset import deterministic_split_indices
from evaluation.fid import compute_monet_fid

def load_models(checkpoint,device):
    # Inspect metadata first so the correct generator topology is constructed.
    try:
        ck = safe_torch_load(checkpoint, map_location=device)
        if checkpoint_architecture_matches(ck) and "models" in ck:
            generator_version = ck.get("generator_version", "v2")
            models = CycleGAN.build(device, generator_version=generator_version)
            models.load_state_dict(ck["models"], strict=True)
            metadata = {"experiment": ck.get("experiment", "unknown"),
                        "config": ck.get("config", {}),
                        "generator_version": generator_version}
        else:
            raise ValueError("Not a current project checkpoint")
    except (KeyError, ValueError, TypeError):
        models = CycleGAN.build(device, generator_version="v2")
        load_legacy_v2_checkpoint(checkpoint, models, device)
        metadata = {"experiment": "legacy", "config": {}, "generator_version": "v2"}
    models.G_photo_to_monet.eval(); models.G_monet_to_photo.eval()
    return models, metadata

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--data-root',type=Path,default=Path('dataset')); p.add_argument('--limit',type=int,default=100); p.add_argument('--output',type=Path,default=Path('outputs/metrics/evaluation.json')); p.add_argument('--fid',action='store_true',help='Also compute standard Inception FID (requires torchmetrics[image])'); a=p.parse_args()
    if a.limit < 2: raise ValueError('--limit must be at least 2')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); models, metadata=load_models(a.checkpoint,device)
    photos=ImageFolderDataset(a.data_root/'photo',strict_size=True); monet=ImageFolderDataset(a.data_root/'monet',strict_size=True)
    cfg=metadata.get("config", {})
    if metadata.get("experiment") in {"baseline_v1", "baseline_v2", "baseline_v3"}:
        _, photo_indices = deterministic_split_indices(len(photos), cfg.get("validation_fraction", 0.1), cfg.get("seed", 42) + 1)
        _, monet_indices = deterministic_split_indices(len(monet), cfg.get("validation_fraction", 0.1), cfg.get("seed", 42))
        split_name = "held-out validation split"
    else:
        photo_indices=list(range(len(photos))); monet_indices=list(range(len(monet)))
        split_name = "sorted dataset prefix (not guaranteed held out)"
    n = min(a.limit, len(photo_indices))
    rows = []
    with torch.inference_mode():
        for i in range(n):
            index=photo_indices[i]
            x=photos[index].unsqueeze(0).to(device); y=models.G_photo_to_monet(x); rec=models.G_monet_to_photo(y)
            row={"filename":photos.image_paths[index].name,"cycle_mae":cycle_mae(rec,x),**edge_similarity(y,x)}; rows.append(row)
    summary={"count":n,"evaluation_split":split_name,"experiment":metadata.get("experiment"),"mean_cycle_mae":sum(r['cycle_mae'] for r in rows)/n,
             "mean_edge_magnitude_mae":sum(r['edge_magnitude_mae'] for r in rows)/n,
             "mean_edge_similarity":sum(r['edge_similarity_1_over_1_plus_mae'] for r in rows)/n,
             "note":"Edge similarity measures coarse gradient-magnitude retention, not artistic quality. Compare all experiments using identical images."}
    if a.fid:
        summary['fid'] = compute_monet_fid(models, monet, photos, device, limit=min(n, len(monet_indices)), monet_indices=monet_indices, photo_indices=photo_indices)
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps({"summary":summary,"per_image":rows},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2)); print('Saved:',a.output)
if __name__=='__main__':main()
