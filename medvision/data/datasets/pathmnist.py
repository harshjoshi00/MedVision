"""
PathMNIST Dataset (from MedMNIST)
==================================

107,180 pathology images of colorectal cancer tissue, classified into
9 tissue types. Part of the MedMNIST benchmark suite.

Source: https://medmnist.com/
Paper:  Yang et al., "MedMNIST v2" (2023)

Expected directory structure:
    root/
    └── pathmnist.npz   # Downloaded from MedMNIST
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

PATHMNIST_CLASSES = [
    "Adipose",
    "Background",
    "Debris",
    "Lymphocytes",
    "Mucus",
    "Smooth Muscle",
    "Normal Colon Mucosa",
    "Cancer-associated Stroma",
    "Colorectal Adenocarcinoma Epithelium",
]


class PathMNISTDataset(MedicalImageDataset):
    """PathMNIST — 9-class colorectal cancer tissue classification.

    Uses the NPZ format from MedMNIST for efficient loading.
    Images are 28×28 by default but can be resized via target_size.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        cache_images: bool = True,  # Small enough to cache
    ):
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="pathmnist",
            num_classes=9,
            class_names=PATHMNIST_CLASSES,
            task_type="multiclass",
            domain="pathology",
            total_samples=107180,
            estimated_size_gb=0.2,  # Very compact in NPZ
        )

    def _load_metadata(self) -> None:
        """Load PathMNIST from NPZ file."""
        npz_path = self.root / "pathmnist.npz"

        if not npz_path.exists():
            # Try downloading via medmnist
            npz_path = self._try_download()
            if npz_path is None:
                raise FileNotFoundError(
                    f"pathmnist.npz not found in {self.root}. "
                    f"Download from https://medmnist.com/ or run:\n"
                    f"  pip install medmnist && python -c "
                    f"\"import medmnist; medmnist.PathMNIST(root='{self.root}', download=True)\""
                )

        data = np.load(str(npz_path))

        # MedMNIST NPZ keys: train_images, train_labels, val_images, etc.
        split_map = {"train": "train", "val": "val", "test": "test"}
        split_key = split_map.get(self.split, "train")

        images = data[f"{split_key}_images"]  # (N, 28, 28, 3)
        labels = data[f"{split_key}_labels"].squeeze()  # (N,)

        # Store as list of paths (dummy — we use indices) and labels
        self._images = images
        self._image_paths = [f"pathmnist_{split_key}_{i}" for i in range(len(images))]
        self._image_labels = labels.astype(np.int64)

    def _try_download(self) -> Optional[Path]:
        """Attempt to download PathMNIST data."""
        try:
            import medmnist
            from medmnist import PathMNIST as _PathMNIST

            _PathMNIST(root=str(self.root), download=True, split="train")
            npz_path = self.root / "pathmnist.npz"
            if npz_path.exists():
                return npz_path
        except ImportError:
            pass
        return None

    def _load_image(self, path: str) -> np.ndarray:
        """Override: load from in-memory array instead of disk."""
        # Extract index from dummy path
        parts = path.split("_")
        idx = int(parts[-1])
        return self._images[idx]  # Already uint8 RGB

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.tensor(int(self._image_labels[index]), dtype=torch.long)

    @property
    def patient_ids(self) -> List[str]:
        # PathMNIST uses official benchmark splits (NCT-CRC-HE-100K vs CRC-VAL-HE-7K)
        # Individual patient IDs are not in the MedMNIST NPZ
        return [f"pathmnist_{self.split}_{i}" for i in range(len(self._image_labels))]
