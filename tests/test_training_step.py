import torch
from models.cyclegan import CycleGAN
from config import TrainConfig
from training.trainer import CycleGANTrainer

def test_all_experiment_objectives_complete_finite_step(tmp_path):
    x=torch.randn(1,3,64,64)
    y=torch.randn(1,3,64,64)
    for experiment in ("baseline", "identity", "structure"):
        torch.manual_seed(123)
        models=CycleGAN.build("cpu",base_channels=8,residual_blocks=1)
        cfg=TrainConfig(image_size=64,epochs=2,amp=False,structure_downsample=2)
        trainer=CycleGANTrainer(models,cfg,experiment,"cpu",tmp_path/experiment)
        values=trainer.train_step(y,x)
        assert all(torch.isfinite(torch.tensor(v)) for v in values.values())
        assert values["identity"] == 0.0 if experiment == "baseline" else values["identity"] > 0.0
        assert values["structure"] == 0.0 if experiment != "structure" else values["structure"] > 0.0


def test_replay_buffer_capacity_and_checkpoint_roundtrip():
    from training.trainer import ImageReplayBuffer
    pool = ImageReplayBuffer(capacity=2)
    x = torch.randn(1, 3, 8, 8)
    assert pool.query(x).shape == x.shape
    pool.query(torch.randn_like(x))
    pool.query(torch.randn_like(x))
    assert len(pool.images) == 2
    state = pool.state_dict()
    clone = ImageReplayBuffer(capacity=2)
    clone.load_state_dict(state)
    assert len(clone.images) == 2
    assert all(image.device.type == "cpu" for image in clone.images)


def test_v3_learning_rate_schedule_has_20_constant_then_20_decay_epochs(tmp_path):
    torch.manual_seed(1)
    models = CycleGAN.build("cpu", base_channels=8, residual_blocks=1)
    cfg = TrainConfig(image_size=64, epochs=40, amp=False, lr_decay_start_fraction=0.5, replay_buffer_size=0)
    trainer = CycleGANTrainer(models, cfg, "baseline_v3", "cpu", tmp_path / "schedule")
    lr = trainer.optimizer_G.param_groups[0]["lr"]
    observed = []
    for _ in range(40):
        observed.append(lr)
        trainer.optimizer_G.step()
        trainer.optimizer_D_monet.step()
        trainer.optimizer_D_photo.step()
        for scheduler in trainer.schedulers:
            scheduler.step()
        lr = trainer.optimizer_G.param_groups[0]["lr"]
    assert all(abs(v - cfg.learning_rate) < 1e-12 for v in observed[:20])
    assert observed[20] < cfg.learning_rate
    assert observed[-1] > 0
    assert lr == 0.0
