"""
VinDr-CXR Dataset
=================

18,000 chest X-rays with bounding box annotations for 22 local findings
and 6 global labels, annotated by experienced radiologists.

Source: https://vindr.ai/datasets/cxr
Paper:  Nguyen et al., "VinDr-CXR" (2020)

Expected directory structure:
    root/
    ├── train/
    │   ├── xxxxx.dicom (or .png)
    │   └── ...
    ├── test/
    ├── annotations/
    │   ├── annotations_train.csv
    │   └── annotations_test.csv
    └── image_labels_train.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

VINDR_CLASSES = [
    "Aortic enlargement",
    "Atelectasis",
    "Calcification",
    "Cardiomegaly",
    "Clavicle fracture",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Enlarged PA",
    "ILD",
    "Infiltration",
    "Lung Opacity",
    "Lung cavity",
    "Lung cyst",
    "Mediastinal shift",
    "Nodule/Mass",
    "Pleural effusion",
    "Pleural thickening",
    "Pneumothorax",
    "Pulmonary fibrosis",
    "Rib fracture",
    "No finding",
]


class VinDrCXRDataset(MedicalImageDataset):
    """VinDr-CXR dataset — multi-label chest X-ray classification."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        val_ratio: float = 0.1,
        cache_images: bool = False,
    ):
        self.val_ratio = val_ratio
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="vindr_cxr",
            num_classes=len(VINDR_CLASSES),
            class_names=VINDR_CLASSES,
            task_type="multilabel",
            domain="chest_xray",
            total_samples=18000,
            estimated_size_gb=3.0,
        )

    def _load_metadata(self) -> None:
        """Parse VinDr-CXR annotations."""
        # Try image-level labels first
        label_file = self.root / "image_labels_train.csv"
        if not label_file.exists():
            label_file = self.root / "annotations" / "annotations_train.csv"

        if not label_file.exists():
            raise FileNotFoundError(
                f"VinDr-CXR labels not found in {self.root}. "
                f"Expected image_labels_train.csv or annotations/annotations_train.csv"
            )

        df = pd.read_csv(label_file)

        # Aggregate per-image labels (annotations may have multiple rows per image)
        image_labels = {}
        if "image_id" in df.columns and "class_name" in df.columns:
            for _, row in df.iterrows():
                img_id = row["image_id"]
                class_name = row["class_name"]
                if img_id not in image_labels:
                    image_labels[img_id] = set()
                image_labels[img_id].add(class_name)
        elif "image_id" in df.columns:
            # Already aggregated format
            label_cols = [c for c in df.columns if c != "image_id"]
            for _, row in df.iterrows():
                img_id = row["image_id"]
                labels = set()
                for col in label_cols:
                    if row[col] == 1:
                        labels.add(col)
                image_labels[img_id] = labels

        # Build multi-hot vectors
        all_image_ids = list(image_labels.keys())

        from medvision.data.group_split import split_groups, validate_no_group_leakage

        # Train/val/test split
        if self.split == "test":
            test_dir = self.root / "test"
            if test_dir.exists():
                all_image_ids = [p.stem for p in test_dir.glob("*")]
        else:
            indices = list(range(len(all_image_ids)))
            train_idx, val_idx, _ = split_groups(
                indices=indices,
                groups=all_image_ids,
                val_ratio=self.val_ratio,
                test_ratio=0.0,
                seed=42,
                stratify=False,
            )

            if self.split == "val":
                all_image_ids = [all_image_ids[i] for i in val_idx]
            else:
                all_image_ids = [all_image_ids[i] for i in train_idx]

        # Build final lists
        self._image_paths = []
        self._image_labels = []
        self._patient_ids = []

        for img_id in all_image_ids:
            # Find image file
            img_path = None
            for ext in [".png", ".jpg", ".jpeg", ".dicom", ".dcm"]:
                for subdir in ["train", "test", ""]:
                    candidate = self.root / subdir / f"{img_id}{ext}" if subdir else self.root / f"{img_id}{ext}"
                    if candidate.exists():
                        img_path = candidate
                        break
                if img_path:
                    break

            if img_path is None:
                continue

            # Multi-hot encoding
            label_vec = np.zeros(len(VINDR_CLASSES), dtype=np.float32)
            if img_id in image_labels:
                for finding in image_labels[img_id]:
                    if finding in VINDR_CLASSES:
                        label_vec[VINDR_CLASSES.index(finding)] = 1.0

            self._image_paths.append(str(img_path))
            self._image_labels.append(label_vec)
            self._patient_ids.append(img_id)

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.from_numpy(self._image_labels[index])

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])
