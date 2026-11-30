import torch
from models.cyclegan import CycleGAN
from training.checkpoint import load_legacy_v2_checkpoint

def test_legacy_v2_key_mapping_is_strict(tmp_path):
    source=CycleGAN.build("cpu")
    legacy={
        "architecture":"baseline_cyclegan_v2_resize_convolution", "epoch":10,
        "Hope":source.G_photo_to_monet.state_dict(),
        "Mark":source.G_monet_to_photo.state_dict(),
        "Malice":source.D_monet.state_dict(),
        "Havoc":source.D_photo.state_dict(),
        "history":[],
    }
    path=tmp_path/"legacy.pt"; torch.save(legacy,path)
    target=CycleGAN.build("cpu")
    epoch,history=load_legacy_v2_checkpoint(path,target,"cpu")
    assert epoch==10 and history==[]
