"""
Visualization tools for medical image model interpretability.

Implements Grad-CAM for understanding which regions of medical
images the model focuses on — critical for clinical trust.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM).

    Generates visual explanations for model predictions by computing
    the gradient of the target class with respect to the final
    convolutional feature maps.

    Essential for medical AI:
    - Verify model looks at clinically relevant regions
    - Detect shortcut learning (e.g., focusing on labels, not anatomy)
    - Build clinician trust in model decisions

    Example:
        gradcam = GradCAM(model, target_layer="stage3")
        heatmap = gradcam(image, class_idx=5)  # e.g., "Pneumothorax"
        overlay = gradcam.overlay(image, heatmap)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[str] = None,
    ):
        self.model = model
        self.model.eval()

        self._gradients = None
        self._activations = None

        # Find target layer
        if target_layer is None:
            # Default: last stage before pooling
            target_layer = self._find_last_conv_layer()

        # Register hooks
        target = dict(model.named_modules())[target_layer]
        target.register_forward_hook(self._save_activation)
        target.register_full_backward_hook(self._save_gradient)

    def _find_last_conv_layer(self) -> str:
        """Find the last convolutional/attention layer."""
        last_conv = None
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.MultiheadAttention)):
                last_conv = name
        if last_conv is None:
            # Fallback to any named module
            names = [n for n, _ in self.model.named_modules() if n]
            last_conv = names[-2] if len(names) > 1 else names[0]
        return last_conv

    def _save_activation(self, module, input, output):
        if isinstance(output, Tensor):
            self._activations = output.detach()
        elif isinstance(output, tuple):
            self._activations = output[0].detach()

    def _save_gradient(self, module, grad_input, grad_output):
        if isinstance(grad_output, tuple):
            self._gradients = grad_output[0].detach()
        else:
            self._gradients = grad_output.detach()

    @torch.enable_grad()
    def __call__(
        self,
        image: Tensor,
        class_idx: Optional[int] = None,
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap.

        Args:
            image: Input image tensor (1, C, H, W) or (C, H, W)
            class_idx: Target class index (None = predicted class)

        Returns:
            Heatmap as numpy array of shape (H, W) with values in [0, 1]
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        image = image.requires_grad_(True)

        # Forward pass
        output = self.model(image)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward pass for target class
        self.model.zero_grad()
        target = output[0, class_idx]
        target.backward()

        # Compute Grad-CAM
        if self._gradients is None or self._activations is None:
            return np.zeros((image.shape[2], image.shape[3]))

        gradients = self._gradients
        activations = self._activations

        # Handle different activation shapes
        if gradients.dim() == 3:
            # (B, N, D) — sequence format from transformer
            weights = gradients.mean(dim=1, keepdim=True)
            cam = (weights * activations).sum(dim=-1)
            # Reshape to 2D
            seq_len = cam.shape[1]
            h = w = int(seq_len ** 0.5)
            cam = cam.reshape(1, h, w)
        elif gradients.dim() == 4:
            # (B, C, H, W) — spatial format from conv
            weights = gradients.mean(dim=[2, 3], keepdim=True)
            cam = (weights * activations).sum(dim=1, keepdim=True)
            cam = cam.squeeze(1)
        else:
            return np.zeros((image.shape[2], image.shape[3]))

        # ReLU + normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Resize to input resolution
        cam = F.interpolate(
            cam.unsqueeze(0) if cam.dim() == 2 else cam.unsqueeze(0),
            size=(image.shape[2], image.shape[3]),
            mode="bilinear",
            align_corners=False,
        )

        return cam.squeeze().cpu().numpy()

    @staticmethod
    def overlay(
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4,
        colormap: str = "jet",
    ) -> np.ndarray:
        """Overlay Grad-CAM heatmap on the original image.

        Args:
            image: Original image (H, W, 3) uint8
            heatmap: Grad-CAM heatmap (H, W) float [0, 1]
            alpha: Overlay transparency
            colormap: Matplotlib colormap name

        Returns:
            Overlaid image (H, W, 3) uint8
        """
        import matplotlib.pyplot as plt

        # Apply colormap
        cm = plt.get_cmap(colormap)
        heatmap_colored = cm(heatmap)[:, :, :3]  # Drop alpha
        heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

        # Resize heatmap to match image
        if heatmap_colored.shape[:2] != image.shape[:2]:
            from PIL import Image as PILImage
            heatmap_pil = PILImage.fromarray(heatmap_colored)
            heatmap_pil = heatmap_pil.resize(
                (image.shape[1], image.shape[0]), PILImage.BILINEAR
            )
            heatmap_colored = np.array(heatmap_pil)

        # Blend
        overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
        return overlay
