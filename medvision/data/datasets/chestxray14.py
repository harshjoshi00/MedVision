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

        # Load split files
        if self.split == "test":
            split_file = self.root / "test_list.txt"
            if split_file.exists():
                with open(split_file) as f:
                    filenames = [line.strip() for line in f if line.strip()]
            else:
                # Fallback: use last 20% of data
                all_names = list(self._all_labels.keys())
                filenames = all_names[int(len(all_names) * 0.8):]
        else:
            split_file = self.root / "train_val_list.txt"
            if split_file.exists():
                with open(split_file) as f:
                    all_train = [line.strip() for line in f if line.strip()]
            else:
                all_names = list(self._all_labels.keys())
                all_train = all_names[:int(len(all_names) * 0.8)]

            # Split train into train/val
            rng = np.random.RandomState(42)
            indices = rng.permutation(len(all_train))
            val_size = int(len(all_train) * self.val_ratio)

            if self.split == "val":
                filenames = [all_train[i] for i in indices[:val_size]]
            else:  # train
                filenames = [all_train[i] for i in indices[val_size:]]

        # Build image paths — images may be in subdirectories
        self._image_paths = []
        self._image_labels = []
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

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.from_numpy(self._image_labels[index])
