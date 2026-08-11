"""
Abstract base class for all MedVision datasets.

Enforces a standardized interface so the unified data pipeline
can treat all datasets identically, regardless of their source format.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset


@dataclass
class DatasetInfo:
    """Metadata about a dataset — used by the pipeline and evaluation."""

    name: str
    num_classes: int
    class_names: List[str]
    task_type: str  # "multilabel" | "multiclass" | "binary"
    domain: str  # "chest_xray" | "retinal" | "dermatology" | "pathology"
    total_samples: int = 0
    image_size: Tuple[int, int] = (224, 224)

    # Storage budget (compressed size in GB)
    estimated_size_gb: float = 0.0


class MedicalImageDataset(Dataset, abc.ABC):
    """Abstract base class for all medical image datasets.

    All MedVision datasets must implement:
        - _load_metadata(): Parse labels/annotations
        - _get_image_path(index): Return path to image file
        - _get_label(index): Return label tensor

    Provides:
        - Standardized __getitem__ returning dict
        - Automatic image loading and transform application
        - Dataset metadata via .info property
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
        cache_images: bool = False,
    ):
        """
        Args:
            root: Root directory containing the dataset
            split: Dataset split — 'train', 'val', or 'test'
            transform: Image transform/augmentation pipeline
            target_size: Resize images to this (H, W)
            cache_images: Cache loaded images in memory (for small datasets)
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.target_size = target_size
        self.cache_images = cache_images
        self._image_cache: Dict[int, np.ndarray] = {}

        # Ensure root directory exists
        if not self.root.exists():
            self.root.mkdir(parents=True, exist_ok=True)

        # Load metadata (file lists, labels, etc.)
        self._load_metadata()

    @property
    @abc.abstractmethod
    def info(self) -> DatasetInfo:
        """Return dataset metadata."""
        ...

    @abc.abstractmethod
    def _load_metadata(self) -> None:
        """Load and parse dataset annotations/labels.

        Must populate:
            self._image_paths: List[str]  — paths to all images in the split
            self._labels: Any  — labels in dataset-specific format
        """
        ...

    @abc.abstractmethod
    def _get_image_path(self, index: int) -> str:
        """Return the file path for the image at the given index."""
        ...

    @abc.abstractmethod
    def _get_label(self, index: int) -> Tensor:
        """Return the label tensor for the image at the given index.

        For multilabel: FloatTensor of shape (num_classes,)
        For multiclass: LongTensor scalar
        """
        ...

    def _load_image(self, path: str) -> np.ndarray:
        """Load an image from disk.

        Handles common medical image formats (PNG, JPEG, DICOM).
        Returns RGB numpy array of shape (H, W, 3) with values in [0, 255].
        """
        path = str(path)

        if path.endswith(".dcm"):
            from medvision.utils.medical import ensure_3_channels, load_dicom, normalize_to_uint8

            image = load_dicom(path)
            image = normalize_to_uint8(image)
            image = ensure_3_channels(image)
        else:
            image = np.array(Image.open(path).convert("RGB"))

        return image

    def __len__(self) -> int:
        return len(self._image_paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Get a single sample.

        Returns:
            Dict with keys:
                - "image": Transformed image tensor (C, H, W)
                - "label": Label tensor
                - "metadata": Dict with dataset name, index, path, etc.
        """
        # Load image (with optional caching)
        if self.cache_images and index in self._image_cache:
            image = self._image_cache[index]
        else:
            image_path = self._get_image_path(index)
            image = self._load_image(image_path)
            if self.cache_images:
                self._image_cache[index] = image

        # Resize to target size
        img_pil = Image.fromarray(image)
        if img_pil.size != (self.target_size[1], self.target_size[0]):
            img_pil = img_pil.resize(
                (self.target_size[1], self.target_size[0]),
                Image.BILINEAR,
            )
        image = np.array(img_pil)

        # Apply transforms
        if self.transform is not None:
            transformed = self.transform(image=image)
            if isinstance(transformed, dict):
                image = transformed["image"]
            else:
                image = transformed

        # Convert to tensor if not already
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0

        # Get label
        label = self._get_label(index)

        return {
            "image": image,
            "label": label,
            "metadata": {
                "dataset": self.info.name,
                "task_type": self.info.task_type,
                "index": index,
                "path": str(self._get_image_path(index)),
            },
        }

    def get_class_weights(self) -> Tensor:
        """Compute inverse-frequency class weights for handling imbalance.

        Returns:
            Weight tensor of shape (num_classes,)
        """
        if self.info.task_type == "multilabel":
            # For multilabel: weight per class based on positive frequency
            labels = torch.stack([self._get_label(i) for i in range(len(self))])
            pos_freq = labels.mean(dim=0)
            weights = 1.0 / (pos_freq + 1e-6)
            weights = weights / weights.sum() * len(weights)
        else:
            # For multiclass: weight per class based on class frequency
            labels = torch.tensor([self._get_label(i).item() for i in range(len(self))])
            class_counts = torch.bincount(labels, minlength=self.info.num_classes).float()
            weights = 1.0 / (class_counts + 1e-6)
            weights = weights / weights.sum() * len(weights)

        return weights

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  root={self.root},\n"
            f"  split={self.split},\n"
            f"  samples={len(self)},\n"
            f"  task={self.info.task_type},\n"
            f"  classes={self.info.num_classes}\n"
            f")"
        )
