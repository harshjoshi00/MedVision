"""
Medical image utilities.

Handles DICOM loading, windowing, and medical-image-specific processing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


def load_dicom(
    path: Union[str, Path],
    apply_windowing: bool = True,
    window_center: Optional[float] = None,
    window_width: Optional[float] = None,
) -> np.ndarray:
    """Load a DICOM file and return as a numpy array.

    Args:
        path: Path to the DICOM file
        apply_windowing: Apply window/level to map to display range
        window_center: Custom window center (uses DICOM metadata if None)
        window_width: Custom window width (uses DICOM metadata if None)

    Returns:
        Image as float32 numpy array normalized to [0, 1]
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError(
            "pydicom is required for DICOM loading. "
            "Install with: pip install pydicom"
        )

    ds = pydicom.dcmread(str(path))
    pixel_array = ds.pixel_array.astype(np.float32)

    # Apply rescale slope/intercept if present
    slope = getattr(ds, "RescaleSlope", 1.0)
    intercept = getattr(ds, "RescaleIntercept", 0.0)
    pixel_array = pixel_array * float(slope) + float(intercept)

    # Apply windowing
    if apply_windowing:
        if window_center is None:
            window_center = getattr(ds, "WindowCenter", None)
            if isinstance(window_center, pydicom.multival.MultiValue):
                window_center = float(window_center[0])
            elif window_center is not None:
                window_center = float(window_center)

        if window_width is None:
            window_width = getattr(ds, "WindowWidth", None)
            if isinstance(window_width, pydicom.multival.MultiValue):
                window_width = float(window_width[0])
            elif window_width is not None:
                window_width = float(window_width)

        if window_center is not None and window_width is not None:
            pixel_array = apply_window(pixel_array, window_center, window_width)
        else:
            # Fallback: min-max normalization
            pmin, pmax = pixel_array.min(), pixel_array.max()
            if pmax > pmin:
                pixel_array = (pixel_array - pmin) / (pmax - pmin)

    return pixel_array


def apply_window(
    image: np.ndarray,
    center: float,
    width: float,
) -> np.ndarray:
    """Apply DICOM windowing (window/level adjustment).

    Maps the image intensities to [0, 1] using the specified
    window center and width. This is how radiologists view X-rays
    and CT scans — different windows highlight different tissues.

    Common windows:
        Lung:    center=-600, width=1500
        Bone:    center=400,  width=1800
        Soft:    center=40,   width=400
        Brain:   center=40,   width=80
    """
    lower = center - width / 2.0
    upper = center + width / 2.0
    image = np.clip(image, lower, upper)
    image = (image - lower) / (upper - lower)
    return image.astype(np.float32)


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize image to uint8 range [0, 255]."""
    if image.dtype == np.uint8:
        return image
    img_min, img_max = image.min(), image.max()
    if img_max > img_min:
        image = (image - img_min) / (img_max - img_min) * 255
    return image.astype(np.uint8)


def ensure_3_channels(image: np.ndarray) -> np.ndarray:
    """Convert single-channel grayscale to 3-channel RGB.

    Medical images are often grayscale but many pretrained models
    expect 3-channel input. This replicates the channel 3 times.
    """
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[-1] == 1:
        image = np.concatenate([image, image, image], axis=-1)
    return image


def compute_dataset_statistics(
    image_paths: list[str],
    sample_size: int = 1000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std for a dataset.

    Samples a subset of images to estimate statistics efficiently.
    Used for normalization during training.

    Returns:
        Tuple of (mean, std) arrays, each of shape (3,)
    """
    from PIL import Image

    rng = np.random.default_rng(42)
    indices = rng.choice(len(image_paths), min(sample_size, len(image_paths)), replace=False)

    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for idx in indices:
        img = np.array(Image.open(image_paths[idx]).convert("RGB")) / 255.0
        pixel_sum += img.sum(axis=(0, 1))
        pixel_sq_sum += (img**2).sum(axis=(0, 1))
        pixel_count += img.shape[0] * img.shape[1]

    mean = pixel_sum / pixel_count
    std = np.sqrt(pixel_sq_sum / pixel_count - mean**2)

    return mean.astype(np.float32), std.astype(np.float32)
