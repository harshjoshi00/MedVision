"""
Multi-dataset balanced sampler for distributed training.

Ensures that each dataset contributes proportionally to each training
batch, preventing larger datasets from dominating gradient updates.
"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class MultiDatasetBalancedSampler(Sampler[int]):
    """Balanced sampler across multiple concatenated datasets.

    Given a ConcatDataset of N sub-datasets, this sampler ensures that
    each mini-batch draws approximately equal samples from each dataset.

    Strategy:
        1. Oversample smaller datasets / undersample larger datasets
        2. Each epoch sees all samples from the smallest dataset
           and a proportional random subset from larger datasets
        3. Supports distributed training (splits indices across ranks)

    Args:
        dataset_sizes: List of sizes for each sub-dataset
        samples_per_dataset: Target samples per dataset per epoch (None = use median)
        shuffle: Shuffle within each dataset
        seed: Random seed for reproducibility
        rank: Distributed rank (0-indexed)
        world_size: Total number of distributed processes
    """

    def __init__(
        self,
        dataset_sizes: List[int],
        samples_per_dataset: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.dataset_sizes = dataset_sizes
        self.num_datasets = len(dataset_sizes)
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

        # Compute cumulative offsets for the concatenated dataset
        self.offsets = [0]
        for size in dataset_sizes:
            self.offsets.append(self.offsets[-1] + size)

        # Target samples per dataset per epoch
        if samples_per_dataset is None:
            # Use median dataset size
            self.samples_per_dataset = int(np.median(dataset_sizes))
        else:
            self.samples_per_dataset = samples_per_dataset

        self.total_size = self.samples_per_dataset * self.num_datasets

        # Ensure divisibility by world_size
        self.total_size = math.ceil(self.total_size / self.world_size) * self.world_size
        self.num_samples_per_rank = self.total_size // self.world_size

    def __iter__(self) -> Iterator[int]:
        rng = np.random.RandomState(self.seed + self.epoch)

        all_indices = []

        for ds_idx in range(self.num_datasets):
            ds_size = self.dataset_sizes[ds_idx]
            offset = self.offsets[ds_idx]

            # Create indices for this dataset
            ds_indices = np.arange(ds_size)

            if self.shuffle:
                rng.shuffle(ds_indices)

            # Resample to target count
            if ds_size >= self.samples_per_dataset:
                # Undersample: take random subset
                ds_indices = ds_indices[:self.samples_per_dataset]
            else:
                # Oversample: repeat with random selection
                repeats = self.samples_per_dataset // ds_size
                remainder = self.samples_per_dataset % ds_size
                ds_indices = np.concatenate([
                    np.tile(ds_indices, repeats),
                    rng.choice(ds_indices, remainder, replace=False) if remainder > 0 else [],
                ]).astype(np.int64)

            # Add offset to get global indices
            all_indices.extend((ds_indices + offset).tolist())

        # Shuffle all indices together
        if self.shuffle:
            rng.shuffle(all_indices)

        # Pad to make divisible by world_size
        while len(all_indices) < self.total_size:
            all_indices.append(all_indices[rng.randint(len(all_indices))])

        # Distribute across ranks
        per_rank = len(all_indices) // self.world_size
        start = self.rank * per_rank
        end = start + per_rank
        rank_indices = all_indices[start:end]

        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples_per_rank

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic shuffling in distributed training."""
        self.epoch = epoch
