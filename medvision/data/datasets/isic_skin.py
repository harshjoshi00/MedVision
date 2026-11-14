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

        # Search for metadata CSV (patient_id, lesion_id)
        meta_df = None
        for meta_name in [
            "ISIC_2019_Training_Metadata.csv",
            "ISIC2019_Training_Metadata.csv",
            "metadata.csv",
            "ISIC_Metadata.csv",
            "meta.csv",
        ]:
            meta_path = self.root / meta_name
            if meta_path.exists():
                meta_df = pd.read_csv(meta_path)
                break

        if meta_df is not None:
            # Merge on image column
            meta_img_col = next((c for c in ["image", "image_id", "isic_id", "Image"] if c in meta_df.columns), meta_df.columns[0])
            df = df.merge(meta_df, left_on=image_col, right_on=meta_img_col, how="left", suffixes=("", "_meta"))

        # Find images directory
        img_dir = self.root / "images"
        if not img_dir.exists():
            img_dir = self.root / "ISIC_2019_Training_Input"
        if not img_dir.exists():
            img_dir = self.root  # Images in root

        # Extract patient_id and lesion_id hierarchy
        patient_col = next((c for c in ["patient_id", "patient_code", "subject_id", "patientId", "Patient_ID"] if c in df.columns), None)
        lesion_col = next((c for c in ["lesion_id", "lesionId", "lesion_name", "Lesion_ID"] if c in df.columns), None)

        all_paths = []
        all_labels = []
        all_groups = []
        all_patient_ids = []
        all_lesion_ids = []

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

            # Determine entity group key: patient_id -> lesion_id -> image_id
            p_id = str(row[patient_col]) if (patient_col and pd.notna(row[patient_col])) else None
            l_id = str(row[lesion_col]) if (lesion_col and pd.notna(row[lesion_col])) else None

            if p_id:
                group_key = f"patient_{p_id}"
            elif l_id:
                group_key = f"lesion_{l_id}"
            else:
                group_key = f"image_{img_name}"

            all_paths.append(str(img_path))
            all_labels.append(label)
            all_groups.append(group_key)
            all_patient_ids.append(p_id or f"anon_patient_{img_name}")
            all_lesion_ids.append(l_id or f"anon_lesion_{img_name}")

        # Strict group-aware partitioning with seed=42
        from medvision.data.group_split import split_groups, validate_no_group_leakage

        indices = list(range(len(all_paths)))
        train_idx, val_idx, test_idx = split_groups(
            indices=indices,
            groups=all_groups,
            labels=all_labels,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            seed=42,
            stratify=True,
        )

        if self.split == "test":
            sel = test_idx
        elif self.split == "val":
            sel = val_idx
        else:
            sel = train_idx

        self._image_paths = [all_paths[i] for i in sel]
        self._image_labels = [all_labels[i] for i in sel]
        self._patient_ids = [all_patient_ids[i] for i in sel]
        self._lesion_ids = [all_lesion_ids[i] for i in sel]
        self._split_indices = sel

        # Validate no leakage between train and val/test
        if len(train_idx) > 0 and len(val_idx) > 0:
            train_p = [all_patient_ids[i] for i in train_idx if not all_patient_ids[i].startswith("anon_")]
            val_p = [all_patient_ids[i] for i in val_idx if not all_patient_ids[i].startswith("anon_")]
            test_p = [all_patient_ids[i] for i in test_idx if not all_patient_ids[i].startswith("anon_")]
            if train_p and val_p:
                validate_no_group_leakage(train_p, val_p, test_p if test_p else None, entity_name="ISIC Patient")

            train_l = [all_lesion_ids[i] for i in train_idx if not all_lesion_ids[i].startswith("anon_")]
            val_l = [all_lesion_ids[i] for i in val_idx if not all_lesion_ids[i].startswith("anon_")]
            test_l = [all_lesion_ids[i] for i in test_idx if not all_lesion_ids[i].startswith("anon_")]
            if train_l and val_l:
                validate_no_group_leakage(train_l, val_l, test_l if test_l else None, entity_name="ISIC Lesion")

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.tensor(self._image_labels[index], dtype=torch.long)

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])

    @property
    def lesion_ids(self) -> List[str]:
        return getattr(self, "_lesion_ids", [])

    @property
    def labels(self) -> List[int]:
        return getattr(self, "_image_labels", [])
