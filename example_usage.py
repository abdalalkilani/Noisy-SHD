#!/usr/bin/env python3
"""Minimal Noisy SHD loading example.

Run:
    python example_usage.py

The default example downloads only the small variable-parameters archive. Change
`archives` to "all" or another group name to fetch more conditions.
"""

import os

from torch.utils.data import DataLoader

from noisy_shd_dataset import NoisySHDDataset, collate_spikes


RECORD_ID = os.environ.get("NOISY_SHD_ZENODO_RECORD_ID", "21313625")


def main() -> None:
    dataset = NoisySHDDataset(
        root="data/noisy-shd",
        record_id=RECORD_ID,
        archives="sinusoidal-variable-parameters",
        split="train",
        download=True,
    )

    print(f"Loaded {len(dataset)} training examples")

    sample = dataset[0]
    print("Single sample:")
    print(f"  label: {sample['label'].item()}")
    print(f"  speaker: {sample['speaker'].item()}")
    print(f"  spikes: {len(sample['times'])} events")
    print(f"  condition: {sample['metadata']['condition']}")
    print(f"  parameters: {sample['metadata']['parameters']}")

    loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_spikes)
    batch = next(iter(loader))
    print("Batch:")
    print(f"  labels shape: {tuple(batch['labels'].shape)}")
    print(f"  first sample spikes: {len(batch['times'][0])} events")


if __name__ == "__main__":
    main()
