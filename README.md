# Noisy SHD Tutorial

This folder contains a small PyTorch tutorial for using the Noisy SHD Zenodo dataset.

Dataset record: https://zenodo.org/records/21313625

DOI: https://doi.org/10.5281/zenodo.21313624

Start with `quickstart.py`. It is the short copy/paste version: it checks
whether one small archive is already downloaded locally, downloads it from
Zenodo if missing, extracts it, and wraps the HDF5 files in a
`torch.utils.data.Dataset`.

`noisy_shd_dataset.py` is a fuller version with archive selection and checksum
verification. It is useful later, but it is not the first thing new users need.

## Setup

Install the small set of Python dependencies:

```bash
pip install -r requirements.txt
```

The published Zenodo record ID is already set in the example code, so users do
not need to edit it.

## Quick Start

Run the short example:

```bash
python quickstart.py
```

By default, the example downloads only:

```text
noisy-shd-v1.0.0__sinusoidal-variable-parameters.tar.gz
```

This is the smallest archive and is useful for a quick smoke test. To download
a different archive with `quickstart.py`, set `NOISY_SHD_ARCHIVE`:

```bash
NOISY_SHD_ARCHIVE=natural-cafe python quickstart.py
```

Available `quickstart.py` archive options:

```text
sinusoidal-variable   # default, smallest
sinusoidal-fixed
sinusoidal-random
natural-airport
natural-babble
natural-cafe
natural-cafeteria
```

## Fuller Loader

For checksum verification and archive groups such as `all` or `natural`, use
`noisy_shd_dataset.py`.

Archive groups:

```text
all
sinusoidal
sinusoidal-fixed-phase
sinusoidal-random-phase
sinusoidal-variable-parameters
natural
natural-airport-announcements-4
natural-babble-1
natural-cafe-1
natural-cafeteria-1
```

Examples:

```python
# Fixed-phase sinusoidal conditions only.
dataset = NoisySHDDataset(
    root="data/noisy-shd",
    record_id=RECORD_ID,
    archives="sinusoidal-fixed-phase",
    split="train",
    condition="fixed_phase",
    download=True,
)

# Cafe natural-noise overlays only.
dataset = NoisySHDDataset(
    root="data/noisy-shd",
    record_id=RECORD_ID,
    archives="natural-cafe-1",
    split="test",
    family="natural_noise",
    condition="cafe-1",
    download=True,
)

# One specific sinusoidal parameter subset from the manifest.
dataset = NoisySHDDataset(
    root="data/noisy-shd",
    record_id=RECORD_ID,
    archives="sinusoidal-fixed-phase",
    split="train",
    condition="fixed_phase",
    parameters_contains=("frequency_hz=10", "amplitude=0.4"),
    download=True,
)
```

## Returned Sample

Each item is a dictionary:

```python
sample = dataset[0]

sample["times"]     # torch.float32 tensor of spike times
sample["units"]     # torch.long tensor of spike unit/channel IDs
sample["label"]     # torch.long digit label
sample["speaker"]   # torch.long speaker ID
sample["metadata"]  # manifest row for the source HDF5 file
```

Spike trains are variable length, so use the provided collate function:

```python
from torch.utils.data import DataLoader
from noisy_shd_dataset import collate_spikes

loader = DataLoader(dataset, batch_size=32, collate_fn=collate_spikes)
batch = next(iter(loader))
```

## Notes

- The data files themselves are not stored in this GitHub repo.
- Downloaded archives and extracted HDF5 files are cached under `data/noisy-shd/`.
- Checksums are read from the Zenodo `SHA256SUMS.txt` file.
- The HDF5 layout used by each split file is:
  - `labels`
  - `spikes/times`
  - `spikes/units`
  - `extra/speaker`

## Citation

Please cite the Zenodo dataset DOI:

```text
https://doi.org/10.5281/zenodo.21313624
```
