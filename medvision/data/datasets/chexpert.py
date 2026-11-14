"""
CheXpert Dataset (Stanford)
===========================

224,316 chest radiographs from 65,240 patients with 14 observation labels.
Notable for its "uncertainty" labels (-1) which can be handled via
different strategies (U-Zeros, U-Ones, U-MultiClass).

Labels: No Finding, Enlarged Cardiomediastinum, Cardiomegaly, Lung Opacity,
        Lung Lesion, Edema, Consolidation, Pneumonia, Atelectasis,
        Pneumothorax, Pleural Effusion, Pleural Other, Fracture, Support Devices

Source: https://stanfordmlgroup.github.io/competitions/chexpert/

Expected directory structure:
    root/
    ├── CheXpert-v1.0-small/   # or CheXpert-v1.0/
    │   ├── train/
    │   │   ├── patient00001/
    │   │   │   └── study1/
    │   │   │       └── view1_frontal.jpg
    │   │   └── ...
    │   ├── valid/
    │   ├── train.csv
    │   └── valid.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from medvision.data.datasets.base import DatasetInfo, MedicalImageDataset

CHEXPERT_CLASSES = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

# Competition uses these 5 pathologies for evaluation
CHEXPERT_COMPETITION_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
]


class CheXpertDataset(MedicalImageDataset):
    """CheXpert dataset — multi-label classification with uncertainty.

    Supports three strategies for handling uncertain labels (-1):
        - 'U-Zeros': Treat uncertain as negative (0)
        - 'U-Ones':  Treat uncertain as positive (1)
        - 'U-Ignore': Mask uncertain labels during loss computation
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        uncertainty_strategy: str = "U-Zeros",
        use_competition_labels: bool = False,
        val_ratio: float = 0.1,
        cache_images: bool = False,
    ):
        """
        Args:
            root: Path to CheXpert root directory
            split: 'train', 'val', or 'test'
            uncertainty_strategy: How to handle -1 labels
            use_competition_labels: Only use the 5 competition pathologies
            val_ratio: Fraction of training data for validation
        """
        self.uncertainty_strategy = uncertainty_strategy
        self.use_competition_labels = use_competition_labels
        self.val_ratio = val_ratio

        if use_competition_labels:
            self._active_classes = CHEXPERT_COMPETITION_CLASSES
        else:
            self._active_classes = CHEXPERT_CLASSES

        super().__init__(root, split, transform, target_size, cache_images)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            name="chexpert",
            num_classes=len(self._active_classes),
            class_names=self._active_classes,
            task_type="multilabel",
            domain="chest_xray",
            total_samples=224316,
            estimated_size_gb=11.0,  # Small version
        )

    def _load_metadata(self) -> None:
        """Parse CheXpert CSV files."""
        # Find the dataset version directory
        data_dir = None
        for candidate in ["CheXpert-v1.0-small", "CheXpert-v1.0", "."]:
            candidate_path = self.root / candidate
            if candidate_path.exists():
                data_dir = candidate_path
                break

        if data_dir is None:
            raise FileNotFoundError(
                f"CheXpert data not found in {self.root}. "
                f"Expected CheXpert-v1.0-small/ or CheXpert-v1.0/"
            )

        # Load CSV
        if self.split == "test":
            csv_path = data_dir / "valid.csv"  # CheXpert "valid" = our test
        else:
            csv_path = data_dir / "train.csv"

        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)

        # Extract labels
        label_cols = self._active_classes
        labels = df[label_cols].values.astype(np.float32)

        # Handle uncertainty labels
        if self.uncertainty_strategy == "U-Zeros":
            labels[labels == -1] = 0.0
        elif self.uncertainty_strategy == "U-Ones":
            labels[labels == -1] = 1.0
        elif self.uncertainty_strategy == "U-Ignore":
            pass  # Keep -1, handle in loss function
        else:
            raise ValueError(f"Unknown uncertainty strategy: {self.uncertainty_strategy}")

        # Handle NaN
        labels = np.nan_to_num(labels, nan=0.0)

        # Extract patient IDs and study IDs from paths
        # Format: CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg
        import re
        from medvision.data.group_split import split_groups, validate_no_group_leakage

        def _extract_pid(p_str: str) -> str:
            m = re.search(r"(patient\d+)", str(p_str))
            if m:
                return m.group(1)
            parts = Path(p_str).parts
            for pt in parts:
                if "patient" in pt.lower():
                    return pt
            return "anon_patient"

        def _extract_sid(p_str: str) -> str:
            pid = _extract_pid(p_str)
            m = re.search(r"(study\d+)", str(p_str))
            sid = m.group(1) if m else "study1"
            return f"{pid}_{sid}"

        patient_ids = [_extract_pid(p) for p in paths]
        study_ids = [_extract_sid(p) for p in paths]

        if self.split in ("train", "val"):
            # Group-aware split on patient level with seed=42
            indices = list(range(len(paths)))
            train_idx, val_idx, _ = split_groups(
                indices=indices,
                groups=patient_ids,
                labels=labels,
                val_ratio=self.val_ratio,
                test_ratio=0.0,
                seed=42,
                stratify=True,
            )

            sel_idx = val_idx if self.split == "val" else train_idx
            paths = paths[sel_idx]
            labels = labels[sel_idx]
            patient_ids = [patient_ids[i] for i in sel_idx]
            study_ids = [study_ids[i] for i in sel_idx]

            # Validate zero patient and study overlap between train and val
            train_p = [patient_ids[i] for i in train_idx]
            val_p = [patient_ids[i] for i in val_idx]
            validate_no_group_leakage(train_p, val_p, entity_name="CheXpert Patient")

        self._image_paths = []
        self._image_labels = []
        self._patient_ids = []
        self._study_ids = []

        for i, path_str in enumerate(paths):
            # CheXpert paths are relative: CheXpert-v1.0-small/train/patient.../...
            img_path = self.root / path_str
            if not img_path.exists():
                # Try removing the version prefix
                parts = Path(path_str).parts
                if len(parts) > 1:
                    img_path = data_dir / "/".join(parts[1:])

            self._image_paths.append(str(img_path))
            self._image_labels.append(labels[i])
            self._patient_ids.append(patient_ids[i])
            self._study_ids.append(study_ids[i])

    def _get_image_path(self, index: int) -> str:
        return self._image_paths[index]

    def _get_label(self, index: int) -> Tensor:
        return torch.from_numpy(self._image_labels[index])

    @property
    def patient_ids(self) -> List[str]:
        return getattr(self, "_patient_ids", [])

    @property
    def study_ids(self) -> List[str]:
        return getattr(self, "_study_ids", [])
