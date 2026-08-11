"""
Synthetic Dummy Medical Dataset.

Generates random synthetic medical images and labels on-the-fly.
Useful for debugging, testing training pipelines, and benchmarking
throughput without needing real dataset downloads.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset


class DummyMedicalDataset(MedicalImageDataset):
    """Synthetic dataset for quick testing and debugging."""

    def __init__(
        self,
        root: str = "./data/dummy",
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        num_samples: int = 200,
        num_classes: int = 14,
        task_type: str = "multiclass",
        cache_images: bool = False,
    ):
        self._num_samples = num_samples
        self._num_classes = num_classes
        self._task_type = task_type
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="dummy",
            num_classes=self._num_classes,
            class_names=[f"finding_{i}" for i in range(self._num_classes)],
            task_type=self._task_type,
            domain="synthetic",
            total_samples=self._num_samples,
            estimated_size_gb=0.01,
        )

    def _load_metadata(self) -> None:
        """Generate synthetic image paths and labels."""
        # Create dummy directory if not exists
        self.root.mkdir(parents=True, exist_ok=True)

        rng = np.random.RandomState(42 if self.split == "train" else 43)

        self._image_paths = [f"dummy_{self.split}_{i}" for i in range(self._num_samples)]

        if self._task_type == "multilabel":
            # Multi-hot random binary vectors
            self._image_labels = rng.randint(0, 2, size=(self._num_samples, self._num_classes)).astype(np.float32)
        else:
            # Multi-class random label indices
            self._image_labels = rng.randint(0, self._num_classes, size=(self._num_samples,)).astype(np.int64)

        # Generate cached synthetic noise images (with realistic medical shape patterns)
        self._synthetic_images = []
        for i in range(self._num_samples):
            # Generate 224x224 grayscale-like pattern repeated across 3 channels
            base = rng.randint(40, 200, size=self.target_size, dtype=np.uint8)
            img = np.stack([base, base, base], axis=-1)
            self._synthetic_images.append(img)

    def _load_image(self, path: str) -> np.ndarray:
        """Return synthetic image array."""
        parts = path.split("_")
        idx = int(parts[-1]) % len(self._synthetic_images)
        return self._synthetic_images[idx]

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        label = self._image_labels[index]
        if self._task_type == "multilabel":
            return torch.from_numpy(label)
        return torch.tensor(int(label), dtype=torch.long)
