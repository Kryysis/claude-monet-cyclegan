from pathlib import Path
import csv, math, time, random
import torch
from torch import nn

from models.generator_registry import (
    generator_architecture_id,
    checkpoint_architecture_matches,
)
from losses.objectives import CycleGANLosses
from .checkpoint import atomic_torch_save, capture_rng_state, restore_rng_state, safe_torch_load


class ImageReplayBuffer:
    """CycleGAN image pool: occasionally return an older generated image to D."""
    def __init__(self, capacity=50):
        self.capacity = int(capacity)
        self.images = []

    def query(self, batch):
        if self.capacity <= 0:
            return batch.detach()
        returned = []
        for image in batch.detach():
            image = image.unsqueeze(0)
            if len(self.images) < self.capacity:
                self.images.append(image[0].float().cpu().clone())
                returned.append(image)
            elif random.random() > 0.5:
                index = random.randrange(self.capacity)
                old = self.images[index].unsqueeze(0).to(device=batch.device, dtype=batch.dtype)
                self.images[index] = image[0].float().cpu().clone()
                returned.append(old)
            else:
                returned.append(image)
        return torch.cat(returned, dim=0)

    def state_dict(self):
        return {"capacity": self.capacity, "images": self.images}

    def load_state_dict(self, state):
        if int(state.get("capacity", self.capacity)) != self.capacity:
            raise ValueError("Replay buffer capacity differs from checkpoint")
        self.images = [image.detach().float().cpu().clone() for image in state.get("images", [])]
        if len(self.images) > self.capacity:
            raise ValueError("Checkpoint replay buffer exceeds configured capacity")

class CycleGANTrainer:
    def __init__(self, models, config, experiment, device, output_dir, loader_generators=None, generator_version="v3"):
        if experiment not in {"baseline", "baseline_v1", "baseline_v2", "baseline_v3", "identity", "structure"}:
            raise ValueError(f"Unknown experiment: {experiment}")
        config.validate()
        self.models, self.cfg, self.experiment = models, config, experiment
        self.generator_version = str(generator_version).lower()
        self.device = torch.device(device)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loader_generators = loader_generators or {}
        self.losses = CycleGANLosses(self.device, config.structure_downsample)
        self.fake_monet_pool = ImageReplayBuffer(config.replay_buffer_size)
        self.fake_photo_pool = ImageReplayBuffer(config.replay_buffer_size)
        self.optimizer_G = torch.optim.Adam(
            list(models.G_photo_to_monet.parameters()) + list(models.G_monet_to_photo.parameters()),
            lr=config.learning_rate, betas=(config.beta1, config.beta2))
        self.optimizer_D_monet = torch.optim.Adam(models.D_monet.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
        self.optimizer_D_photo = torch.optim.Adam(models.D_photo.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
        enabled = bool(config.amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=enabled)
        self.amp_enabled = enabled
        self.history = []
        self.epoch = 0
        self.global_step = 0
        self.run_epochs_completed = 0
        self.run_start_epoch = None
        self.schedulers = self._build_schedulers()

    def _build_schedulers(self):
        # Linear decay over this run's epochs, after the configured fraction.
        total = self.cfg.epochs
        start = int(total * self.cfg.lr_decay_start_fraction)
        def factor(epoch_index):
            if self.experiment == "baseline_v3" and total <= 1:
                return 1.0
            if self.experiment != "baseline_v3":
                # Preserve the historical scheduler semantics for legacy runs
                # and checkpoints; the corrected 20/20 schedule is V3-specific.
                if epoch_index < start: return 1.0
                remaining = max(1, total - start)
                return max(0.0, (total - epoch_index) / remaining)
            # LambdaLR index 0 is the LR used for epoch 1. Keep epochs
            # [1, start] constant, then use positive LR for each remaining
            # epoch and reach zero immediately after the final planned epoch.
            if epoch_index < start: return 1.0
            remaining = max(1, total - start)
            return max(0.0, (total - epoch_index) / (remaining + 1))
        return [torch.optim.lr_scheduler.LambdaLR(opt, factor) for opt in
                (self.optimizer_G, self.optimizer_D_monet, self.optimizer_D_photo)]

    def autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp_enabled) if self.device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    def train_step(self, real_monet, real_photo):
        m = self.models
        real_monet = real_monet.to(self.device, non_blocking=True)
        real_photo = real_photo.to(self.device, non_blocking=True)
        for net in (m.G_photo_to_monet, m.G_monet_to_photo, m.D_monet, m.D_photo): net.train()

        # Generator phase: discriminator parameters are frozen, but gradients
        # still flow through discriminator operations into generated images.
        for p in m.D_monet.parameters(): p.requires_grad_(False)
        for p in m.D_photo.parameters(): p.requires_grad_(False)
        self.optimizer_G.zero_grad(set_to_none=True)
        with self.autocast():
            fake_monet = m.G_photo_to_monet(real_photo)
            fake_photo = m.G_monet_to_photo(real_monet)
            rec_photo = m.G_monet_to_photo(fake_monet)
            rec_monet = m.G_photo_to_monet(fake_photo)
            adv_photo_to_monet = self.losses.generator_adversarial(m.D_monet(fake_monet))
            adv_monet_to_photo = self.losses.generator_adversarial(m.D_photo(fake_photo))
            cycle_photo = self.losses.reconstruction(rec_photo, real_photo)
            cycle_monet = self.losses.reconstruction(rec_monet, real_monet)
            cycle_total = cycle_photo + cycle_monet
            identity_total = torch.zeros((), device=self.device)
            if self.experiment in {"identity", "structure"}:
                identity_monet = m.G_photo_to_monet(real_monet)
                identity_photo = m.G_monet_to_photo(real_photo)
                identity_total = (self.losses.reconstruction(identity_monet, real_monet)
                                  + self.losses.reconstruction(identity_photo, real_photo))
            structure_total = torch.zeros((), device=self.device)
            if self.experiment == "structure":
                # Coarse grayscale gradient magnitude: preserve large boundaries,
                # not every high-frequency photographic texture/brush stroke.
                structure_total = self.losses.structure(fake_monet, real_photo)
            loss_g = (adv_photo_to_monet + adv_monet_to_photo
                      + self.cfg.lambda_cycle * cycle_total
                      + (self.cfg.lambda_identity * identity_total if self.experiment in {"identity", "structure"} else 0.0)
                      + (self.cfg.lambda_structure * structure_total if self.experiment == "structure" else 0.0))
        self.scaler.scale(loss_g).backward()
        self.scaler.step(self.optimizer_G)
        for p in m.D_monet.parameters(): p.requires_grad_(True)
        for p in m.D_photo.parameters(): p.requires_grad_(True)

        # Replay pools stabilize discriminator updates by mixing current fakes
        # with previously generated samples (standard CycleGAN image-pool scheme).
        fake_monet_for_d = self.fake_monet_pool.query(fake_monet.detach())
        fake_photo_for_d = self.fake_photo_pool.query(fake_photo.detach())
        self.optimizer_D_monet.zero_grad(set_to_none=True)
        with self.autocast():
            d_monet = self.losses.discriminator(m.D_monet(real_monet), m.D_monet(fake_monet_for_d))
        self.scaler.scale(d_monet).backward()
        self.scaler.step(self.optimizer_D_monet)

        self.optimizer_D_photo.zero_grad(set_to_none=True)
        with self.autocast():
            d_photo = self.losses.discriminator(m.D_photo(real_photo), m.D_photo(fake_photo_for_d))
        self.scaler.scale(d_photo).backward()
        self.scaler.step(self.optimizer_D_photo)
        self.scaler.update()
        self.global_step += 1

        values = {
            "generator": loss_g, "g_adv_photo_to_monet": adv_photo_to_monet,
            "g_adv_monet_to_photo": adv_monet_to_photo, "cycle": cycle_total,
            "cycle_photo": cycle_photo, "cycle_monet": cycle_monet,
            "identity": identity_total, "structure": structure_total,
            "d_monet": d_monet, "d_photo": d_photo,
        }
        result = {k: float(v.detach().float().item()) for k, v in values.items()}
        bad = [k for k, v in result.items() if not math.isfinite(v)]
        if bad: raise FloatingPointError(f"Non-finite loss(es): {bad}; values={result}")
        return result

    def train_epoch(self, monet_loader, photo_loader, epoch):
        if len(monet_loader) == 0 or len(photo_loader) == 0:
            raise RuntimeError("An image-domain loader is empty.")
        photo_iter = iter(photo_loader)
        totals, steps = {}, 0
        for step, monet in enumerate(monet_loader, 1):
            try: photo = next(photo_iter)
            except StopIteration:
                photo_iter = iter(photo_loader)
                photo = next(photo_iter)
            values = self.train_step(monet, photo)
            for key, value in values.items(): totals[key] = totals.get(key, 0.0) + value
            steps += 1
            if step == 1 or step % self.cfg.log_interval == 0 or step == len(monet_loader):
                print(f"Epoch {epoch:03d} | step {step:03d}/{len(monet_loader):03d} | "
                      f"G {values['generator']:.4f} | cycle {values['cycle']:.4f} | "
                      f"D_M {values['d_monet']:.4f} | D_P {values['d_photo']:.4f}")
        return {k: v / max(steps, 1) for k, v in totals.items()}

    def save_checkpoint(self, path=None):
        path = Path(path or self.output_dir / "latest.pt")
        payload = {
            "architecture": generator_architecture_id(self.generator_version), "generator_version": self.generator_version,
	    "experiment": self.experiment,
            "epoch": self.epoch, "global_step": self.global_step,
            "run_epochs_completed": self.run_epochs_completed,
            "run_start_epoch": self.run_start_epoch,
            "config": self.cfg.to_dict(), "models": self.models.state_dict(),
            "optimizer_G": self.optimizer_G.state_dict(),
            "optimizer_D_monet": self.optimizer_D_monet.state_dict(),
            "optimizer_D_photo": self.optimizer_D_photo.state_dict(),
            "scaler": self.scaler.state_dict(),
            "schedulers": [s.state_dict() for s in self.schedulers],
            "history": self.history,
            "rng_state": capture_rng_state(self.loader_generators),
            "replay_buffers": {
                "fake_monet": self.fake_monet_pool.state_dict(),
                "fake_photo": self.fake_photo_pool.state_dict(),
            },
        }
        atomic_torch_save(payload, path)
        return path

    def resume(self, path):
        # Keep RNG byte tensors on CPU; load_state_dict copies model/optimizer
        # tensors to the active parameter devices as appropriate.
        ckpt = safe_torch_load(path, map_location="cpu")
        if not checkpoint_architecture_matches(ckpt):
            raise ValueError(
                f"Architecture mismatch: {ckpt.get('architecture')}, "
                f"generator version: {ckpt.get('generator_version')}"
    	    )
        saved_generator_version = ckpt.get("generator_version", "v2")
        if saved_generator_version != self.generator_version:
            raise ValueError(
                f"Generator version mismatch: checkpoint={saved_generator_version}, requested={self.generator_version}"
            )
        if ckpt.get("experiment") != self.experiment:
            raise ValueError(f"Experiment mismatch: checkpoint={ckpt.get('experiment')}, requested={self.experiment}")
        saved_config = ckpt.get("config")
        if saved_config is not None:
            current_config = self.cfg.to_dict()
            # New V3-only config fields did not exist in earlier project
            # checkpoints. For legacy experiment modes, fill those absent
            # fields from the current config before checking compatibility.
            if self.experiment != "baseline_v3":
                for key in ("validation_fraction", "augmentation", "augmentation_resize", "replay_buffer_size"):
                    saved_config.setdefault(key, current_config[key])
            if saved_config != current_config:
                raise ValueError("Training configuration differs from the checkpoint. Resume with the original settings; use a new run/output directory for changed hyperparameters.")
        self.models.load_state_dict(ckpt["models"], strict=True)
        self.optimizer_G.load_state_dict(ckpt["optimizer_G"])
        self.optimizer_D_monet.load_state_dict(ckpt["optimizer_D_monet"])
        self.optimizer_D_photo.load_state_dict(ckpt["optimizer_D_photo"])
        self.scaler.load_state_dict(ckpt.get("scaler", {}))
        for scheduler, state in zip(self.schedulers, ckpt.get("schedulers", [])): scheduler.load_state_dict(state)
        self.epoch = int(ckpt["epoch"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.run_epochs_completed = int(ckpt.get("run_epochs_completed", 0))
        self.run_start_epoch = ckpt.get("run_start_epoch", self.epoch - self.run_epochs_completed + 1)
        self.history = list(ckpt.get("history", []))
        pools = ckpt.get("replay_buffers", {})
        if pools:
            self.fake_monet_pool.load_state_dict(pools["fake_monet"])
            self.fake_photo_pool.load_state_dict(pools["fake_photo"])
        elif self.cfg.replay_buffer_size > 0:
            raise ValueError("Checkpoint lacks replay-buffer state; cannot exactly resume this V3 run")
        restore_rng_state(ckpt.get("rng_state"), self.loader_generators)
        return self.epoch + 1

    def save_history(self):
        path = self.output_dir / "history.csv"
        if not self.history: return path
        keys = list(self.history[0].keys())
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader(); writer.writerows(self.history)
        return path

    def fit(self, monet_loader, photo_loader, start_epoch=1, epochs=None, on_epoch_end=None):
        # `epochs` is the total planned number of fine-tuning epochs for this run.
        # On resume, only the remaining epochs execute; scheduler progress is retained.
        epochs = self.cfg.epochs if epochs is None else int(epochs)
        if epochs < 1: raise ValueError("epochs must be >=1")
        if self.run_start_epoch is None:
            self.run_start_epoch = int(start_epoch)
        if self.run_epochs_completed > epochs:
            raise ValueError(f"Checkpoint already completed {self.run_epochs_completed} epochs, beyond requested total {epochs}.")
        for local_epoch in range(self.run_epochs_completed, epochs):
            epoch = self.run_start_epoch + local_epoch
            start = time.perf_counter()
            losses = self.train_epoch(monet_loader, photo_loader, epoch)
            self.epoch = epoch
            record = {"epoch": epoch, **losses, "seconds": round(time.perf_counter()-start, 2),
                      "lr_generator": self.optimizer_G.param_groups[0]["lr"]}
            self.history.append(record)
            for scheduler in self.schedulers: scheduler.step()
            self.run_epochs_completed = local_epoch + 1
            if self.cfg.save_every_epoch: self.save_checkpoint()
            self.save_history()
            if on_epoch_end is not None: on_epoch_end(epoch)
            print("Epoch summary:", record)
        return self.history
