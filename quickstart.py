#!/usr/bin/env python3
"""Tiny Noisy SHD example: download one archive and load it with PyTorch."""

import os
import tarfile
import urllib.request
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader, Dataset


RECORD_ID = os.getenv("NOISY_SHD_ZENODO_RECORD_ID", "21313625")
ROOT = Path("data/noisy-shd")

ARCHIVES = {
    "sinusoidal-variable": ("noisy-shd-v1.0.0__sinusoidal-variable-parameters.tar.gz", "shd-noise/sinusoidal_noise/variable_parameters"),
    "sinusoidal-fixed": ("noisy-shd-v1.0.0__sinusoidal-fixed-phase.tar.gz", "shd-noise/sinusoidal_noise/fixed_phase"),
    "sinusoidal-random": ("noisy-shd-v1.0.0__sinusoidal-random-phase.tar.gz", "shd-noise/sinusoidal_noise/random_phase"),
    "natural-airport": ("noisy-shd-v1.0.0__natural-airport-announcements-4.tar.gz", "shd-noise/natural_noise/airport-announcements-4"),
    "natural-babble": ("noisy-shd-v1.0.0__natural-babble-1.tar.gz", "shd-noise/natural_noise/babble-1"),
    "natural-cafe": ("noisy-shd-v1.0.0__natural-cafe-1.tar.gz", "shd-noise/natural_noise/cafe-1"),
    "natural-cafeteria": ("noisy-shd-v1.0.0__natural-cafeteria-1.tar.gz", "shd-noise/natural_noise/cafeteria-1"),
}

ARCHIVE_KEY = os.getenv("NOISY_SHD_ARCHIVE", "sinusoidal-variable")
if ARCHIVE_KEY not in ARCHIVES:
    raise RuntimeError(f"Unknown NOISY_SHD_ARCHIVE={ARCHIVE_KEY!r}. Use one of: {sorted(ARCHIVES)}")
ARCHIVE, EXTRACTED_DIR = ARCHIVES[ARCHIVE_KEY]


def download_if_missing():
    extracted = ROOT / EXTRACTED_DIR
    if extracted.exists():
        return ROOT / "shd-noise"

    ROOT.mkdir(parents=True, exist_ok=True)
    archive_path = ROOT / ARCHIVE
    if not archive_path.exists():
        url = f"https://zenodo.org/records/{RECORD_ID}/files/{ARCHIVE}?download=1"
        print(f"Downloading {ARCHIVE}")
        urllib.request.urlretrieve(url, archive_path)

    print(f"Extracting {ARCHIVE}")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(ROOT)
    return ROOT / "shd-noise"


class NoisySHD(Dataset):
    def __init__(self, root=None, split="train"):
        self.root = Path(root) if root is not None else download_if_missing()
        self.files = sorted(self.root.glob(f"**/{split}.h5"))
        if not self.files:
            raise FileNotFoundError(f"No {split}.h5 files found under {self.root}")

        self.index = []
        for path in self.files:
            with h5py.File(path, "r") as h5:
                for i in range(len(h5["labels"])):
                    self.index.append((path, i))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, local_idx = self.index[idx]
        with h5py.File(path, "r") as h5:
            return {
                "times": torch.tensor(h5["spikes/times"][local_idx], dtype=torch.float32),
                "units": torch.tensor(h5["spikes/units"][local_idx], dtype=torch.long),
                "label": torch.tensor(h5["labels"][local_idx], dtype=torch.long),
                "speaker": torch.tensor(h5["extra/speaker"][local_idx], dtype=torch.long),
            }


def collate(batch):
    return {
        "times": [x["times"] for x in batch],
        "units": [x["units"] for x in batch],
        "labels": torch.stack([x["label"] for x in batch]),
        "speakers": torch.stack([x["speaker"] for x in batch]),
    }


if __name__ == "__main__":
    dataset = NoisySHD(split="train")
    print(f"Loaded {len(dataset)} examples")
    sample = dataset[0]
    print(f"First label: {sample['label'].item()}, spikes: {len(sample['times'])}")

    loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate)
    batch = next(iter(loader))
    print(f"Batch labels: {batch['labels'].tolist()}")
