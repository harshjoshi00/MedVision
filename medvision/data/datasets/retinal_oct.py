"""
Retinal OCT Dataset
===================

84,495 Optical Coherence Tomography (OCT) images categorized into
4 classes: CNV, DME, DRUSEN, and NORMAL.

Used for detecting retinal diseases from cross-sectional retinal scans.

Source: https://www.kaggle.com/datasets/paultimothymooney/kermany2018

Expected directory structure:
    root/
    ├── train/
    │   ├── CNV/
    │   │   ├── CNV-xxxxx-1.jpeg
    │   │   └── ...
    │   ├── DME/
    │   ├── DRUSEN/
    │   └── NORMAL/
    ├── val/
    │   └── ... (same structure)
    └── test/
        └── ... (same structure)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

RETINAL_OCT_CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]


class RetinalOCTDataset(MedicalImageDataset):
    """Retinal OCT dataset — 4-class classification.

    Classes:
        CNV:    Choroidal Neovascularization
        DME:    Diabetic Macular Edema
        DRUSEN: Early AMD indicator
        NORMAL: Healthy retina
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
            name="retinal_oct",
            num_classes=4,
            class_names=RETINAL_OCT_CLASSES,
            task_type="multiclass",
            domain="retinal",
            total_samples=84495,
            estimated_size_gb=5.5,
        )

    def _load_metadata(self) -> None:
        """Scan directory structure for images and labels."""
        # Map split names
        split_dir_map = {
            "train": "train",
            "val": "val",
            "test": "test",
        }
        split_dir = self.root / split_dir_map.get(self.split, self.split)

        if not split_dir.exists():
            # Some versions use OCT2017 subdirectory
            alt_dir = self.root / "OCT2017" / split_dir_map.get(self.split, self.split)
            if alt_dir.exists():
                split_dir = alt_dir
            else:
                raise FileNotFoundError(
                    f"Split directory not found: {split_dir}"
                )

        self._image_paths = []
        self._image_labels = []
        self._patient_ids = []

        for class_idx, class_name in enumerate(RETINAL_OCT_CLASSES):
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue

            for img_path in sorted(class_dir.glob("*")):
                if img_path.suffix.lower() in (".jpeg", ".jpg", ".png", ".tif", ".bmp"):
                    self._image_paths.append(str(img_path))
                    self._image_labels.append(class_idx)
                    # Extract patient ID: e.g. CNV-15494-1.jpeg -> CNV-15494
                    stem = img_path.stem
                    pid = stem.rsplit("-", 1)[0] if "-" in stem else stem
                    self._patient_ids.append(pid)

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.tensor(self._image_labels[index], dtype=torch.long)

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])
