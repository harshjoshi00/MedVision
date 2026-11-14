"""
Brain MRI Dataset
=================

Brain MRI dataset categorized into 4 classes:
- GLIOMA: Glioma tumor
- MENINGIOMA: Meningioma tumor
- PITUITARY: Pituitary tumor
- NORMAL: Healthy brain scan

Used for detecting brain tumors and anatomical abnormalities from magnetic resonance imaging (MRI).

Expected directory structure:
    root/
    ├── train/
    │   ├── glioma/
    │   │   ├── image_001.png
    │   │   └── ...
    │   ├── meningioma/
    │   ├── pituitary/
    │   └── normal/
    ├── val/
    │   └── ... (same structure)
    └── test/
        └── ... (same structure)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

BRAIN_MRI_CLASSES = ["glioma", "meningioma", "pituitary", "normal"]


class BrainMRIDataset(MedicalImageDataset):
    """Brain MRI dataset — 4-class classification.

    Classes:
        glioma:      Glioma brain tumor
        meningioma:  Meningioma brain tumor
        pituitary:   Pituitary brain tumor
        normal:      Healthy brain scan
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        cache_images: bool = False,
    ):
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="brain_mri",
            num_classes=4,
            class_names=BRAIN_MRI_CLASSES,
            task_type="multiclass",
            domain="neuroimaging",
            total_samples=7023,
            estimated_size_gb=1.2,
        )

    def _load_metadata(self) -> None:
        """Scan directory structure for brain MRI images and labels."""
        split_dir_map = {
            "train": "train",
            "val": "val",
            "test": "test",
            "training": "train",
            "testing": "test",
        }
        split_dir = self.root / split_dir_map.get(self.split.lower(), self.split)

        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found for Brain MRI dataset: {split_dir}"
            )

        self._image_paths = []
        self._image_labels = []
        self._patient_ids = []

        valid_extensions = (".jpeg", ".jpg", ".png", ".tif", ".tiff", ".bmp", ".dcm")

        for class_idx, class_name in enumerate(BRAIN_MRI_CLASSES):
            # Support both exact case and lowercase/uppercase folder names
            class_dirs = [
                split_dir / class_name,
                split_dir / class_name.lower(),
                split_dir / class_name.upper(),
                split_dir / class_name.capitalize(),
            ]

            target_dir = None
            for cd in class_dirs:
                if cd.exists():
                    target_dir = cd
                    break

            if target_dir is None:
                continue

            for img_path in sorted(target_dir.glob("*")):
                if img_path.suffix.lower() in valid_extensions:
                    self._image_paths.append(str(img_path))
                    self._image_labels.append(class_idx)
                    stem = img_path.stem
                    pid = stem.rsplit("_", 1)[0] if "_" in stem else stem
                    self._patient_ids.append(pid)

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.tensor(self._image_labels[index], dtype=torch.long)

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])
