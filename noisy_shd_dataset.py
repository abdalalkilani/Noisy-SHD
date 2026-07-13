#!/usr/bin/env python3
"""Download and load Noisy SHD as a PyTorch Dataset.

This file is intentionally self-contained so users can copy it into their own
project. The published Zenodo record ID is set below.
"""

import bisect
import csv
import hashlib
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union
from urllib.parse import quote
from urllib.request import Request, urlopen

import h5py
import torch
from torch.utils.data import Dataset


DEFAULT_ZENODO_RECORD_ID = "21313625"

ZENODO_FILE_URL = "https://zenodo.org/records/{record_id}/files/{filename}?download=1"

METADATA_FILES = ("README.md", "MANIFEST.csv", "SHA256SUMS.txt")

ARCHIVE_CONTENTS = {
    "noisy-shd-v1.0.0__sinusoidal-fixed-phase.tar.gz": "shd-noise/sinusoidal_noise/fixed_phase",
    "noisy-shd-v1.0.0__sinusoidal-random-phase.tar.gz": "shd-noise/sinusoidal_noise/random_phase",
    "noisy-shd-v1.0.0__sinusoidal-variable-parameters.tar.gz": "shd-noise/sinusoidal_noise/variable_parameters",
    "noisy-shd-v1.0.0__natural-airport-announcements-4.tar.gz": "shd-noise/natural_noise/airport-announcements-4",
    "noisy-shd-v1.0.0__natural-babble-1.tar.gz": "shd-noise/natural_noise/babble-1",
    "noisy-shd-v1.0.0__natural-cafe-1.tar.gz": "shd-noise/natural_noise/cafe-1",
    "noisy-shd-v1.0.0__natural-cafeteria-1.tar.gz": "shd-noise/natural_noise/cafeteria-1",
}

ARCHIVE_GROUPS = {
    "all": tuple(ARCHIVE_CONTENTS),
    "sinusoidal": (
        "noisy-shd-v1.0.0__sinusoidal-fixed-phase.tar.gz",
        "noisy-shd-v1.0.0__sinusoidal-random-phase.tar.gz",
        "noisy-shd-v1.0.0__sinusoidal-variable-parameters.tar.gz",
    ),
    "sinusoidal-fixed-phase": ("noisy-shd-v1.0.0__sinusoidal-fixed-phase.tar.gz",),
    "sinusoidal-random-phase": ("noisy-shd-v1.0.0__sinusoidal-random-phase.tar.gz",),
    "sinusoidal-variable-parameters": (
        "noisy-shd-v1.0.0__sinusoidal-variable-parameters.tar.gz",
    ),
    "natural": (
        "noisy-shd-v1.0.0__natural-airport-announcements-4.tar.gz",
        "noisy-shd-v1.0.0__natural-babble-1.tar.gz",
        "noisy-shd-v1.0.0__natural-cafe-1.tar.gz",
        "noisy-shd-v1.0.0__natural-cafeteria-1.tar.gz",
    ),
    "natural-airport-announcements-4": (
        "noisy-shd-v1.0.0__natural-airport-announcements-4.tar.gz",
    ),
    "natural-babble-1": ("noisy-shd-v1.0.0__natural-babble-1.tar.gz",),
    "natural-cafe-1": ("noisy-shd-v1.0.0__natural-cafe-1.tar.gz",),
    "natural-cafeteria-1": ("noisy-shd-v1.0.0__natural-cafeteria-1.tar.gz",),
}


ArchiveSelection = Union[str, Sequence[str]]


def _record_id(record_id: Optional[str]) -> str:
    value = record_id or os.environ.get("NOISY_SHD_ZENODO_RECORD_ID") or DEFAULT_ZENODO_RECORD_ID
    if not value:
        raise ValueError(
            "Set the Zenodo record ID with record_id='...' or the "
            "NOISY_SHD_ZENODO_RECORD_ID environment variable."
        )
    return value


def resolve_archives(archives: ArchiveSelection) -> Tuple[str, ...]:
    """Resolve archive group names or explicit archive filenames."""
    if isinstance(archives, str):
        archives = (archives,)

    resolved: List[str] = []
    for item in archives:
        if item in ARCHIVE_GROUPS:
            resolved.extend(ARCHIVE_GROUPS[item])
        elif item in ARCHIVE_CONTENTS:
            resolved.append(item)
        else:
            known = ", ".join(sorted(ARCHIVE_GROUPS))
            raise ValueError(f"Unknown archive/group {item!r}. Known groups: {known}")

    # Preserve order while removing duplicates.
    return tuple(dict.fromkeys(resolved))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sha256sums(path: Path) -> Dict[str, str]:
    checksums: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            checksum, filename = line.split(maxsplit=1)
            checksums[filename] = checksum
    return checksums


def zenodo_url(record_id: str, filename: str) -> str:
    return ZENODO_FILE_URL.format(record_id=record_id, filename=quote(filename))


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "noisy-shd-example/1.0"})

    with urlopen(request) as response:
        total = int(response.headers.get("Content-Length", "0"))
        with tempfile.NamedTemporaryFile(
            delete=False,
            dir=str(destination.parent),
            prefix=destination.name,
            suffix=".part",
        ) as tmp:
            tmp_path = Path(tmp.name)
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(
                        f"\rDownloading {destination.name}: "
                        f"{downloaded / 1e6:.1f}/{total / 1e6:.1f} MB",
                        end="",
                        flush=True,
                    )
            if total:
                print()

    tmp_path.replace(destination)


def ensure_file(record_id: str, root: Path, filename: str, checksums: Optional[Dict[str, str]]) -> None:
    destination = root / filename
    expected = checksums.get(filename) if checksums else None

    if destination.exists() and expected and sha256_file(destination) == expected:
        return
    if destination.exists() and expected is None and destination.stat().st_size > 0:
        return

    print(f"Fetching {filename} from Zenodo")
    download_file(zenodo_url(record_id, filename), destination)

    if expected:
        actual = sha256_file(destination)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {filename}: expected {expected}, got {actual}")


def safe_extract_tar(archive: Path, destination: Path) -> None:
    """Extract a tar file while preventing path traversal."""
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            try:
                target.relative_to(destination)
            except ValueError:
                raise RuntimeError(f"Unsafe archive path: {member.name}")
        tar.extractall(destination)


def ensure_noisy_shd(
    root: Union[str, Path],
    record_id: Optional[str] = None,
    archives: ArchiveSelection = "sinusoidal-variable-parameters",
    extract: bool = True,
) -> Path:
    """Download selected Noisy SHD archives if missing and optionally extract them.

    Parameters
    ----------
    root:
        Local cache directory.
    record_id:
        Zenodo record ID. Can also be supplied with NOISY_SHD_ZENODO_RECORD_ID.
    archives:
        Archive group name, explicit archive filename, or a sequence of either.
        Use "all" to download all archives.
    extract:
        If True, extract archives into `root`.

    Returns
    -------
    Path
        Path to the extracted `shd-noise` directory.
    """
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    record = _record_id(record_id)
    selected_archives = resolve_archives(archives)

    # Download checksums first, then use them to skip already-valid files.
    ensure_file(record, root, "SHA256SUMS.txt", checksums=None)
    checksums = read_sha256sums(root / "SHA256SUMS.txt")

    for filename in ("README.md", "MANIFEST.csv", *selected_archives):
        ensure_file(record, root, filename, checksums)

    if extract:
        for archive_name in selected_archives:
            expected_dir = root / ARCHIVE_CONTENTS[archive_name]
            if expected_dir.exists():
                continue
            print(f"Extracting {archive_name}")
            safe_extract_tar(root / archive_name, root)

    return root / "shd-noise"


class _H5Entry(NamedTuple):
    path: Path
    n_samples: int
    metadata: Dict[str, str]


class NoisySHDDataset(Dataset):
    """PyTorch Dataset wrapper around extracted Noisy SHD HDF5 files."""

    def __init__(
        self,
        root: Union[str, Path] = "data/noisy-shd",
        split: str = "train",
        record_id: Optional[str] = None,
        archives: ArchiveSelection = "sinusoidal-variable-parameters",
        download: bool = True,
        family: Optional[str] = None,
        condition: Optional[str] = None,
        parameters_contains: Optional[Iterable[str]] = None,
        transform=None,
        target_transform=None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.transform = transform
        self.target_transform = target_transform

        if download:
            self.release_root = ensure_noisy_shd(self.root, record_id=record_id, archives=archives)
        elif (self.root / "MANIFEST.csv").exists():
            self.release_root = self.root
        else:
            self.release_root = self.root / "shd-noise"

        manifest = self.release_root / "MANIFEST.csv"
        if not manifest.exists():
            manifest = self.root / "MANIFEST.csv"
        if not manifest.exists():
            raise FileNotFoundError(
                f"Could not find MANIFEST.csv under {self.root}. "
                "Set download=True or point root to an extracted Noisy SHD cache."
            )

        tokens = tuple(parameters_contains or ())
        entries = self._load_entries(manifest, family, condition, tokens)
        if not entries:
            raise RuntimeError(
                "No HDF5 files matched the requested filters. "
                "You may need to download a different archive group."
            )

        self.entries = entries
        self.cumulative_sizes: List[int] = []
        total = 0
        for entry in entries:
            total += entry.n_samples
            self.cumulative_sizes.append(total)

    def _load_entries(
        self,
        manifest: Path,
        family: Optional[str],
        condition: Optional[str],
        tokens: Tuple[str, ...],
    ) -> List[_H5Entry]:
        entries: List[_H5Entry] = []
        with manifest.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["split"] != self.split:
                    continue
                if family is not None and row["family"] != family:
                    continue
                if condition is not None and row["condition"] != condition:
                    continue
                if tokens and not all(token in row["parameters"] for token in tokens):
                    continue

                h5_path = self.release_root / row["release_path"]
                if not h5_path.exists():
                    continue

                with h5py.File(h5_path, "r") as h5:
                    n_samples = len(h5["labels"])
                entries.append(_H5Entry(path=h5_path, n_samples=n_samples, metadata=dict(row)))
        return entries

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, index: int) -> Dict[str, object]:
        if index < 0:
            index = len(self) + index
        if index < 0 or index >= len(self):
            raise IndexError(index)

        file_index = bisect.bisect_right(self.cumulative_sizes, index)
        previous_total = 0 if file_index == 0 else self.cumulative_sizes[file_index - 1]
        local_index = index - previous_total
        entry = self.entries[file_index]

        with h5py.File(entry.path, "r") as h5:
            label = int(h5["labels"][local_index])
            speaker = int(h5["extra/speaker"][local_index])
            times = torch.as_tensor(h5["spikes/times"][local_index], dtype=torch.float32)
            units = torch.as_tensor(h5["spikes/units"][local_index], dtype=torch.long)

        sample = {
            "times": times,
            "units": units,
            "label": torch.tensor(label, dtype=torch.long),
            "speaker": torch.tensor(speaker, dtype=torch.long),
            "metadata": entry.metadata,
        }

        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            sample["label"] = self.target_transform(sample["label"])
        return sample


def collate_spikes(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Collate variable-length spike trains for a PyTorch DataLoader."""
    return {
        "times": [item["times"] for item in batch],
        "units": [item["units"] for item in batch],
        "labels": torch.stack([item["label"] for item in batch]),
        "speakers": torch.stack([item["speaker"] for item in batch]),
        "metadata": [item["metadata"] for item in batch],
    }
