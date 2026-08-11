"""
Medical image augmentation transforms.

Carefully designed for medical images where:
- Excessive color jitter can destroy diagnostic information
- Horizontal flips are generally safe but vertical flips may not be
- Rotation should be constrained (anatomy has orientation)
- Gaussian noise simulates scanner variations
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False

import torch
from torchvision import transforms as T


# ---------------------------------------------------------------------------
# Albumentations-based transforms (preferred — more powerful)
# ---------------------------------------------------------------------------

class MedicalTrainTransform:
    """Training augmentation pipeline for medical images.

    Conservative augmentation strategy that preserves diagnostic information
    while providing sufficient variation for generalization.
    """

    def __init__(
        self,
        img_size: int = 224,
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
        use_albumentations: bool = True,
        use_clahe: bool = True,
    ):
        self.img_size = img_size
        self.mean = mean
        self.std = std

        if use_albumentations and HAS_ALBUMENTATIONS:
            transforms_list = [
                A.RandomResizedCrop(
                    size=(img_size, img_size),
                    scale=(0.7, 1.0),
                    ratio=(0.85, 1.15),
                ),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=15, p=0.3, border_mode=0),
            ]
            if use_clahe:
                transforms_list.append(A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3))
            
            transforms_list.extend([
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MedianBlur(blur_limit=3, p=1.0),
                ], p=0.2),
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.05,  # Low — medical images have specific color meaning
                    hue=0.02,         # Very low — preserve tissue colors
                    p=0.3,
                ),
                A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
                A.CoarseDropout(
                    num_holes_range=(1, 4),
                    hole_height_range=(1, max(2, img_size // 8)),
                    hole_width_range=(1, max(2, img_size // 8)),
                    p=0.2,
                ),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ])
            self.transform = A.Compose(transforms_list)
            self._use_albu = True
        else:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(15),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ])
            self._use_albu = False

    def __call__(self, image: np.ndarray) -> dict | torch.Tensor:
        if self._use_albu:
            return self.transform(image=image)
        else:
            return self.transform(image)


class MedicalEvalTransform:
    """Evaluation transform — deterministic, no augmentation."""

    def __init__(
        self,
        img_size: int = 224,
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
        use_albumentations: bool = True,
    ):
        self.img_size = img_size

        if use_albumentations and HAS_ALBUMENTATIONS:
            scaled_size = int(img_size * 1.14)
            self.transform = A.Compose([
                A.Resize(height=scaled_size, width=scaled_size),
                A.CenterCrop(height=img_size, width=img_size),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ])
            self._use_albu = True
        else:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize(int(img_size * 1.14)),
                T.CenterCrop(img_size),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ])
            self._use_albu = False

    def __call__(self, image: np.ndarray) -> dict | torch.Tensor:
        if self._use_albu:
            return self.transform(image=image)
        else:
            return self.transform(image)


class SSLTransform:
    """Self-supervised learning transform — generates multiple views.

    Creates 2 global crops (224×224) and optionally N local crops (96×96)
    for multi-crop contrastive learning (DINO/BYOL style).
    """

    def __init__(
        self,
        img_size: int = 224,
        local_crop_size: int = 96,
        num_local_crops: int = 6,
        mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        std: Tuple[float, ...] = (0.229, 0.224, 0.225),
    ):
        self.num_local_crops = num_local_crops

        if HAS_ALBUMENTATIONS:
            # Global crop: strong augmentation
            self.global_transform = A.Compose([
                A.RandomResizedCrop(
                    size=(img_size, img_size),
                    scale=(0.4, 1.0),
                ),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.03, p=0.8),
                A.GaussianBlur(blur_limit=(3, 7), p=0.5),
                A.Solarize(p=0.2),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ])

            # Local crop: smaller region, different augmentation
            self.local_transform = A.Compose([
                A.RandomResizedCrop(
                    size=(local_crop_size, local_crop_size),
                    scale=(0.05, 0.4),
                ),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.03, p=0.8),
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ])
            self._use_albu = True
        else:
            self.global_transform = T.Compose([
                T.ToPILImage(),
                T.RandomResizedCrop(img_size, scale=(0.4, 1.0)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.3, 0.3, 0.1, 0.03),
                T.GaussianBlur(kernel_size=5),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ])
            self.local_transform = T.Compose([
                T.ToPILImage(),
                T.RandomResizedCrop(local_crop_size, scale=(0.05, 0.4)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.3, 0.3, 0.1, 0.03),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ])
            self._use_albu = False

    def __call__(self, image: np.ndarray) -> Dict[str, list]:
        """Generate multiple crops from a single image.

        Returns:
            Dict with "global_crops" (list of 2 tensors) and
            "local_crops" (list of N tensors)
        """
        global_crops = []
        for _ in range(2):
            if self._use_albu:
                crop = self.global_transform(image=image)["image"]
            else:
                crop = self.global_transform(image)
            global_crops.append(crop)

        local_crops = []
        for _ in range(self.num_local_crops):
            if self._use_albu:
                crop = self.local_transform(image=image)["image"]
            else:
                crop = self.local_transform(image)
            local_crops.append(crop)

        return {
            "global_crops": global_crops,
            "local_crops": local_crops,
        }
