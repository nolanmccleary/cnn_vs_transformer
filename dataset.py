import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import Config

# All 35 classes in Speech Commands v2, alphabetically sorted.
# Defined as a constant so the label→index mapping is identical across all splits.
CLASSES = sorted([
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five",
    "follow", "forward", "four", "go", "happy", "house", "learn", "left",
    "marvin", "nine", "no", "off", "on", "one", "right", "seven", "sheila",
    "six", "stop", "three", "tree", "two", "up", "visual", "wow", "yes", "zero",
])
LABEL_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}
CLASS_SET = set(CLASSES)


def _pad_or_truncate(waveform: torch.Tensor, max_length: int) -> torch.Tensor:
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    length = waveform.shape[-1]
    if length > max_length:
        waveform = waveform[:, :max_length]
    elif length < max_length:
        waveform = F.pad(waveform, (0, max_length - length))
    return waveform


class SpeechCommandsDataset(Dataset):
    def __init__(self, cfg: Config, subset: str, transform=None):
        self._cfg = cfg
        self._transform = transform
        self._mel = T.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
        )
        self._db = T.AmplitudeToDB()

        Path(cfg.data_root).mkdir(parents=True, exist_ok=True)
        print(f"Loading {subset} split metadata...", flush=True)
        self._raw = torchaudio.datasets.SPEECHCOMMANDS(
            root=cfg.data_root,
            download=True,
            subset=subset,
        )

        # Use get_metadata() — reads filenames only, no audio loading
        print(f"Filtering {len(self._raw)} entries to known classes...", flush=True)
        self._indices = [
            i for i in range(len(self._raw))
            if self._raw.get_metadata(i)[2] in CLASS_SET
        ]
        print(f"  → {len(self._indices)} samples kept.", flush=True)

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        # Audio loaded lazily here, one sample at a time by the DataLoader workers
        waveform, _sr, label, *_ = self._raw[self._indices[idx]]
        waveform = _pad_or_truncate(waveform, self._cfg.max_length_samples)
        spec = self._db(self._mel(waveform))  # (1, 128, 101)
        if self._transform is not None:
            spec = self._transform(spec)
        return spec, LABEL_TO_IDX[label]


def compute_norm_stats(cfg: Config) -> tuple[float, float]:
    cache = cfg.norm_stats_path
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)

    if os.path.exists(cache):
        with open(cache) as f:
            stats = json.load(f)
        print(f"Loaded norm stats: mean={stats['mean']:.4f}, std={stats['std']:.4f}", flush=True)
        return stats["mean"], stats["std"]

    print("Computing norm stats over training set (Welford)...", flush=True)
    dataset = SpeechCommandsDataset(cfg, subset="training", transform=None)

    count = 0
    mean = 0.0
    M2 = 0.0

    for spec, _ in tqdm(dataset, desc="  norm stats", leave=True):
        values = spec.reshape(-1).tolist()
        for x in values:
            count += 1
            delta = x - mean
            mean += delta / count
            delta2 = x - mean
            M2 += delta * delta2

    std = math.sqrt(M2 / count)
    print(f"Norm stats done: mean={mean:.4f}, std={std:.4f}", flush=True)

    with open(cache, "w") as f:
        json.dump({"mean": mean, "std": std}, f)

    return mean, std


class Normalize:
    """Top-level callable so it can be pickled by DataLoader workers."""
    def __init__(self, mean: float, std: float):
        self.mean = mean
        self.std = std

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        return (spec - self.mean) / (self.std + 1e-8)


def get_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader, DataLoader]:
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    mean, std = compute_norm_stats(cfg)
    normalize = Normalize(mean, std)

    print("Building datasets...", flush=True)
    train_ds = SpeechCommandsDataset(cfg, "training", transform=normalize)
    val_ds   = SpeechCommandsDataset(cfg, "validation", transform=normalize)
    test_ds  = SpeechCommandsDataset(cfg, "testing", transform=normalize)
    print("Datasets ready. Building dataloaders...", flush=True)

    loader_kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=False,
        persistent_workers=cfg.num_workers > 0,
        drop_last=False,
    )

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)
    print("Dataloaders ready.", flush=True)

    return train_loader, val_loader, test_loader
