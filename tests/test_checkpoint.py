import torch
from models.cyclegan import CycleGAN
from training.checkpoint import atomic_torch_save, safe_torch_load
from config import ARCHITECTURE_VERSION

def test_atomic_checkpoint_roundtrip(tmp_path):
    model=CycleGAN.build('cpu',base_channels=8,residual_blocks=1)
    path=tmp_path/'latest.pt'
    atomic_torch_save({'architecture':ARCHITECTURE_VERSION,'models':model.state_dict(),'epoch':3},path)
    loaded=safe_torch_load(path)
    assert loaded['epoch']==3
    clone=CycleGAN.build('cpu',base_channels=8,residual_blocks=1)
    clone.load_state_dict(loaded['models'])


def test_replay_buffer_state_is_restored_on_resume(tmp_path):
    from config import TrainConfig
    from training.trainer import CycleGANTrainer
    model = CycleGAN.build("cpu", base_channels=8, residual_blocks=1)
    cfg = TrainConfig(image_size=64, epochs=2, amp=False, replay_buffer_size=2)
    trainer = CycleGANTrainer(model, cfg, "baseline_v3", "cpu", tmp_path / "run")
    trainer.fake_monet_pool.query(torch.randn(1, 3, 8, 8))
    trainer.fake_photo_pool.query(torch.randn(1, 3, 8, 8))
    trainer.epoch = 1
    trainer.run_epochs_completed = 1
    path = trainer.save_checkpoint()

    clone = CycleGAN.build("cpu", base_channels=8, residual_blocks=1)
    resumed = CycleGANTrainer(clone, cfg, "baseline_v3", "cpu", tmp_path / "resume")
    resumed.resume(path)
    assert len(resumed.fake_monet_pool.images) == 1
    assert len(resumed.fake_photo_pool.images) == 1


def test_legacy_config_without_v3_fields_can_resume(tmp_path):
    from config import TrainConfig
    from training.trainer import CycleGANTrainer
    model = CycleGAN.build("cpu", base_channels=8, residual_blocks=1)
    cfg = TrainConfig(image_size=64, epochs=2, amp=False, validation_fraction=0.0)
    trainer = CycleGANTrainer(model, cfg, "baseline", "cpu", tmp_path / "old")
    trainer.epoch = 1
    trainer.run_epochs_completed = 1
    path = trainer.save_checkpoint()
    checkpoint = safe_torch_load(path)
    for key in ("validation_fraction", "augmentation", "augmentation_resize", "replay_buffer_size"):
        checkpoint["config"].pop(key, None)
    atomic_torch_save(checkpoint, path)

    clone = CycleGAN.build("cpu", base_channels=8, residual_blocks=1)
    resumed = CycleGANTrainer(clone, cfg, "baseline", "cpu", tmp_path / "resume")
    assert resumed.resume(path) == 2
