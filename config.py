from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

ExperimentName = Literal["baseline", "baseline_v1", "baseline_v2", "baseline_v3", "identity", "structure"]

@dataclass
class TrainConfig:
    image_size: int = 256
    batch_size: int = 1
    epochs: int = 20                 # additional epochs for this run
    learning_rate: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    lambda_cycle: float = 10.0
    lambda_identity: float = 5.0     # used only in identity/structure experiments
    lambda_structure: float = 0.5    # deliberately modest; validate empirically
    structure_downsample: int = 4   # compare coarse structure, not brushstroke detail
    num_workers: int = 0             # conservative default for Windows
    seed: int = 42
    amp: bool = True
    log_interval: int = 50
    save_every_epoch: bool = True
    sample_count: int = 4
    lr_decay_start_fraction: float = 0.5
    validation_fraction: float = 0.1
    augmentation: bool = False
    augmentation_resize: int = 286
    replay_buffer_size: int = 0

    def validate(self):
        if self.image_size < 64 or self.image_size % 8:
            raise ValueError("image_size must be >=64 and divisible by 8")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.lambda_cycle < 0 or self.lambda_identity < 0 or self.lambda_structure < 0:
            raise ValueError("Loss weights cannot be negative")
        if self.structure_downsample < 1:
            raise ValueError("structure_downsample must be >=1")
        if not 0 <= self.lr_decay_start_fraction < 1:
            raise ValueError("lr_decay_start_fraction must be in [0,1)")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0,1)")
        if self.augmentation and self.augmentation_resize <= self.image_size:
            raise ValueError("augmentation_resize must be larger than image_size when augmentation is enabled")
        if not self.augmentation and self.augmentation_resize < self.image_size:
            raise ValueError("augmentation_resize must be >= image_size")
        if self.replay_buffer_size < 0:
            raise ValueError("replay_buffer_size cannot be negative")

    def to_dict(self):
        return asdict(self)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"
ARCHITECTURE_VERSION = "cyclegan_resnet9_resizeconv_v2"