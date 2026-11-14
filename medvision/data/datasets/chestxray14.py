"""
NIH ChestX-ray14 Dataset
========================

112,120 frontal-view chest X-rays from 30,805 unique patients,
annotated with 14 thoracic pathology labels using NLP-extracted
labels from radiology reports.

Labels: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass,
        Nodule, Pneumonia, Pneumothorax, Consolidation, Edema,
        Emphysema, Fibrosis, Pleural Thickening, Hernia

Source: https://nihcc.app.box.com/v/ChestXray-NIHCC
Paper:  Wang et al., "ChestX-ray8" (CVPR 2017)

Expected directory structure:
    root/
    ├── images/           # All PNG images (images_001/ through images_012/)
    │   ├── 00000001_000.png
    │   ├── 00000001_001.png
    │   └── ...
    ├── Data_Entry_2017.csv    # Labels
    ├── train_val_list.txt     # Official train+val split
    └── test_list.txt          # Official test split
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Callable, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

# The 14 pathology labels in official order
CHESTXRAY14_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


class ChestXray14Dataset(MedicalImageDataset):
    """NIH Chest X-ray14 dataset — multi-label classification.

    Each image may have 0 or more of 14 pathology labels.
    Uses the official train/test split files.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        val_ratio: float = 0.1,
        cache_images: bool = False,
    ):
        """
        Args:
            root: Path to ChestXray14 root directory
            split: 'train', 'val', or 'test'
            transform: Image augmentation pipeline
            target_size: Resize target
            val_ratio: Fraction of training set to use for validation
            cache_images: Cache images in memory
        """
        self.val_ratio = val_ratio
        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="chestxray14",
            num_classes=14,
            class_names=CHESTXRAY14_CLASSES,
            task_type="multilabel",
            domain="chest_xray",
            total_samples=112120,
            estimated_size_gb=42.0,
        )

    def _load_metadata(self) -> None:
        """Parse Data_Entry_2017.csv and split files."""
        # Read the main label file
        label_file = self.root / "Data_Entry_2017.csv"
        if not label_file.exists():
            # Try alternative name
            label_file = self.root / "Data_Entry_2017_v2020.csv"

        if not label_file.exists():
            raise FileNotFoundError(
                f"Label file not found at {label_file}. "
                f"Please download the dataset first."
            )

        df = pd.read_csv(label_file)

        # Parse Finding Labels → multi-hot encoding
        # Format: "Atelectasis|Effusion" or "No Finding"
        self._all_labels = {}
        for _, row in df.iterrows():
            img_name = row["Image Index"]
            findings = str(row["Finding Labels"]).split("|")
            label_vec = np.zeros(14, dtype=np.float32)
            for finding in findings:
                finding = finding.strip()
                if finding in CHESTXRAY14_CLASSES:
                    label_vec[CHESTXRAY14_CLASSES.index(finding)] = 1.0
            self._all_labels[img_name] = label_vec

        # Extract patient IDs from filenames (e.g., '00000001_000.png' -> '00000001')
        from medvision.data.group_split import split_groups, validate_no_group_leakage

        # Load split files
        test_file = self.root / "test_list.txt"
        train_val_file = self.root / "train_val_list.txt"

        if test_file.exists():
            with open(test_file) as f:
                test_filenames = [line.strip() for line in f if line.strip()]
        else:
            all_names = list(self._all_labels.keys())
            # Fallback: group by patient
            p_groups = [name.split("_")[0] for name in all_names]
            _, _, test_indices = split_groups(list(range(len(all_names))), p_groups, val_ratio=0.1, test_ratio=0.2, seed=42)
            test_filenames = [all_names[i] for i in test_indices]

        if train_val_file.exists():
            with open(train_val_file) as f:
                all_train_val = [line.strip() for line in f if line.strip()]
        else:
            all_names = list(self._all_labels.keys())
            p_groups = [name.split("_")[0] for name in all_names]
            train_indices, val_indices, _ = split_groups(list(range(len(all_names))), p_groups, val_ratio=0.1, test_ratio=0.2, seed=42)
            all_train_val = [all_names[i] for i in train_indices + val_indices]

        # Group train_val filenames by patient ID
        train_val_patients = [fname.split("_")[0] for fname in all_train_val]
        train_val_labels = [self._all_labels.get(fname, np.zeros(14, dtype=np.float32)) for fname in all_train_val]

        tv_indices = list(range(len(all_train_val)))
        train_idx, val_idx, _ = split_groups(
            indices=tv_indices,
            groups=train_val_patients,
            labels=train_val_labels,
            val_ratio=self.val_ratio,
            test_ratio=0.0,
            seed=42,
            stratify=True,
        )

        train_filenames = [all_train_val[i] for i in train_idx]
        val_filenames = [all_train_val[i] for i in val_idx]

        if self.split == "test":
            filenames = test_filenames
        elif self.split == "val":
            filenames = val_filenames
        else:
            filenames = train_filenames

        # Build image paths — images may be in subdirectories
        self._image_paths = []
        self._image_labels = []
        self._patient_ids = []
        images_dir = self.root / "images"

        for fname in filenames:
            if fname in self._all_labels:
                # Try direct path first
                img_path = images_dir / fname
                if not img_path.exists():
                    # Search in numbered subdirectories
                    found = list(images_dir.glob(f"**/{fname}"))
                    if found:
                        img_path = found[0]
                    else:
                        continue

                self._image_paths.append(str(img_path))
                self._image_labels.append(self._all_labels[fname])
                self._patient_ids.append(fname.split("_")[0])

        # Validate zero patient overlap between train, val, and test splits
        if train_filenames and val_filenames:
            train_p = [f.split("_")[0] for f in train_filenames]
            val_p = [f.split("_")[0] for f in val_filenames]
            test_p = [f.split("_")[0] for f in test_filenames] if test_filenames else None
            validate_no_group_leakage(train_p, val_p, test_p, entity_name="ChestX-ray14 Patient")

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.from_numpy(self._image_labels[index])

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])
