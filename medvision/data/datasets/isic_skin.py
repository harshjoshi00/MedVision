"""
ISIC Skin Lesion Dataset
========================

70,000+ dermoscopic images for skin lesion classification.
Covers melanoma, basal cell carcinoma, and other skin conditions.

Source: https://challenge.isic-archive.com/

Expected directory structure:
    root/
    ├── images/
    │   ├── ISIC_0000000.jpg
    │   └── ...
    ├── ISIC_2019_Training_GroundTruth.csv
    └── metadata.csv (optional)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

ISIC_CLASSES = [
    "MEL",   # Melanoma
    "NV",    # Melanocytic nevus
    "BCC",   # Basal cell carcinoma
    "AK",    # Actinic keratosis
    "BKL",   # Benign keratosis
    "DF",    # Dermatofibroma
    "VASC",  # Vascular lesion
    "SCC",   # Squamous cell carcinoma
]

ISIC_CLASS_NAMES = [
    "Melanoma",
    "Melanocytic Nevus",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Benign Keratosis",
    "Dermatofibroma",
    "Vascular Lesion",
    "Squamous Cell Carcinoma",
]


class ISICSkinDataset(MedicalImageDataset):
    """ISIC Skin Lesion dataset — multi-class classification."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        cache_images: bool = False,
    ):
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="isic_skin",
            num_classes=len(ISIC_CLASSES),
            class_names=ISIC_CLASS_NAMES,
            task_type="multiclass",
            domain="dermatology",
            total_samples=70000,
            estimated_size_gb=9.0,
        )

    def _load_metadata(self) -> None:
        """Parse ISIC ground truth CSV."""
        # Find ground truth file
        gt_file = None
        for name in [
            "ISIC_2019_Training_GroundTruth.csv",
            "ISIC2019_Training_GroundTruth.csv",
            "ground_truth.csv",
            "labels.csv",
        ]:
            candidate = self.root / name
            if candidate.exists():
                gt_file = candidate
                break

        if gt_file is None:
            raise FileNotFoundError(
                f"ISIC ground truth CSV not found in {self.root}"
            )

        df = pd.read_csv(gt_file)

        # Determine label format
        image_col = df.columns[0]  # Usually "image" or "image_id"

        # Check if one-hot encoded or single label column
        label_cols = [c for c in ISIC_CLASSES if c in df.columns]

        if label_cols:
            # One-hot format: find argmax for each row
            label_matrix = df[label_cols].values
            class_indices = label_matrix.argmax(axis=1)
        elif "diagnosis" in df.columns:
            # Single label column
            class_map = {name: idx for idx, name in enumerate(ISIC_CLASSES)}
            class_indices = df["diagnosis"].map(class_map).values
        else:
            raise ValueError(f"Cannot determine label format in {gt_file}")

        # Find images directory
        img_dir = self.root / "images"
        if not img_dir.exists():
            img_dir = self.root / "ISIC_2019_Training_Input"
        if not img_dir.exists():
            img_dir = self.root  # Images in root

        # Build all samples
        all_paths = []
        all_labels = []

        for idx, row in df.iterrows():
            img_name = str(row[image_col])
            label = int(class_indices[idx])

            # Find image file
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ""]:
                candidate = img_dir / f"{img_name}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            all_paths.append(str(img_path))
            all_labels.append(label)

        # Split
        rng = np.random.RandomState(42)
        indices = rng.permutation(len(all_paths))
        test_size = int(len(all_paths) * self.test_ratio)
        val_size = int(len(all_paths) * self.val_ratio)

        if self.split == "test":
            sel = indices[:test_size]
        elif self.split == "val":
            sel = indices[test_size:test_size + val_size]
        else:
            sel = indices[test_size + val_size:]

        self._image_paths = [all_paths[i] for i in sel]
        self._image_labels = [all_labels[i] for i in sel]

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.tensor(self._image_labels[index], dtype=torch.long)
