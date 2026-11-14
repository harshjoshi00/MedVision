"""
RSNA Pneumonia Detection Dataset
=================================

30,000 chest X-rays from the RSNA Pneumonia Detection Challenge.
Binary classification (Normal vs Pneumonia) with bounding box
annotations for pneumonia regions.

Source: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge

Expected directory structure:
    root/
    ├── stage_2_train_images/
    │   ├── xxxxx.dcm
    │   └── ...
    ├── stage_2_test_images/
    ├── stage_2_train_labels.csv
    └── stage_2_detailed_class_info.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

RSNA_CLASSES = ["Normal", "Pneumonia"]


class RSNAPneumoniaDataset(MedicalImageDataset):
    """RSNA Pneumonia Detection — binary classification."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        val_ratio: float = 0.15,
        cache_images: bool = False,
    ):
        self.val_ratio = val_ratio
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="rsna_pneumonia",
            num_classes=2,
            class_names=RSNA_CLASSES,
            task_type="binary",
            domain="chest_xray",
            total_samples=30000,
            estimated_size_gb=4.0,
        )

    def _load_metadata(self) -> None:
        """Parse RSNA labels CSV."""
        # Find label file
        label_file = None
        for name in ["stage_2_train_labels.csv", "train_labels.csv"]:
            candidate = self.root / name
            if candidate.exists():
                label_file = candidate
                break

        if label_file is None:
            raise FileNotFoundError(
                f"RSNA labels not found in {self.root}. "
                f"Expected stage_2_train_labels.csv"
            )

        df = pd.read_csv(label_file)

        # Aggregate: each patient may have multiple bounding boxes
        # We only need the binary label (Target column)
        patient_labels = df.groupby("patientId")["Target"].max().to_dict()
        all_patients = list(patient_labels.keys())
        all_p_labels = [int(patient_labels[p]) for p in all_patients]

        # Group-aware stratified split with seed=42
        from medvision.data.group_split import split_groups, validate_no_group_leakage

        indices = list(range(len(all_patients)))
        train_idx, val_idx, test_idx = split_groups(
            indices=indices,
            groups=all_patients,
            labels=all_p_labels,
            val_ratio=self.val_ratio,
            test_ratio=self.val_ratio,  # Equal val and test
            seed=42,
            stratify=True,
        )

        train_patients = [all_patients[i] for i in train_idx]
        val_patients = [all_patients[i] for i in val_idx]
        test_patients = [all_patients[i] for i in test_idx]

        validate_no_group_leakage(train_patients, val_patients, test_patients, entity_name="RSNA Patient")

        if self.split == "test":
            selected = test_patients
        elif self.split == "val":
            selected = val_patients
        else:
            selected = train_patients

        # Find image directory
        img_dir = None
        for dirname in ["stage_2_train_images", "train_images", "images"]:
            candidate = self.root / dirname
            if candidate.exists():
                img_dir = candidate
                break

        if img_dir is None:
            img_dir = self.root

        # Build paths
        self._image_paths = []
        self._image_labels = []
        self._patient_ids = []

        for patient_id in selected:
            # Try different extensions
            img_path = None
            for ext in [".dcm", ".png", ".jpg"]:
                candidate = img_dir / f"{patient_id}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            self._image_paths.append(str(img_path))
            self._image_labels.append(int(patient_labels[patient_id]))
            self._patient_ids.append(patient_id)

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.tensor(self._image_labels[index], dtype=torch.long)

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])
