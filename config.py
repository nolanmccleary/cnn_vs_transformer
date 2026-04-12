from dataclasses import dataclass
from pathlib import Path
import torch

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@dataclass
class Config:
    # Audio preprocessing
    sample_rate: int = 16000
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 160
    max_length_samples: int = 16000

    # Model / task
    num_classes: int = 35
    model_name: str = "cnn"

    # Training
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 30
    num_workers: int = 2

    # Paths
    data_root: str = "./data"
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results"

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint_dir) / f"{self.model_name}_best.pt"

    @property
    def norm_stats_path(self) -> Path:
        return Path(self.results_dir) / "norm_stats.json"


def get_config(model_name: str) -> Config:
    return Config(model_name=model_name)
