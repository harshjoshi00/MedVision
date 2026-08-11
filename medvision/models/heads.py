"""
Task-specific heads for MedViT.

These heads attach to the backbone's feature output and produce
task-specific predictions. Designed to be hot-swappable via config.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiLabelHead(nn.Module):
    """Head for multi-label classification tasks.

    Used for datasets like ChestX-ray14 and CheXpert where each image
    can have multiple simultaneous pathology labels.

    Output: raw logits (apply sigmoid externally for probabilities)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes

        if hidden_dim is not None:
            self.head = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Feature vector (B, in_features)
        Returns:
            Logits (B, num_classes) — apply sigmoid for probabilities
        """
        return self.head(x)


class MultiClassHead(nn.Module):
    """Head for multi-class (single-label) classification tasks.

    Used for datasets like RetinalOCT, ISIC, PathMNIST where each image
    belongs to exactly one class.

    Output: raw logits (apply softmax externally for probabilities)
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes

        if hidden_dim is not None:
            self.head = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Feature vector (B, in_features)
        Returns:
            Logits (B, num_classes) — apply softmax for probabilities
        """
        return self.head(x)


class MAEDecoder(nn.Module):
    """Lightweight decoder for Masked Autoencoder pretraining.

    Reconstructs masked patches from the encoder's latent representation.
    Uses a small transformer decoder (much smaller than encoder) to
    keep pretraining efficient.

    Architecture:
        Latent tokens + Mask tokens → Transformer Decoder → Pixel prediction
    """

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int = 256,
        decoder_depth: int = 4,
        decoder_heads: int = 8,
        patch_size: int = 16,
        in_channels: int = 3,
    ):
        super().__init__()
        self.patch_size = patch_size

        # Project encoder features to decoder dimension
        self.decoder_embed = nn.Linear(encoder_dim, decoder_dim)

        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # Decoder transformer blocks
        self.decoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=decoder_dim,
                nhead=decoder_heads,
                dim_feedforward=decoder_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(decoder_depth)
        ])

        self.decoder_norm = nn.LayerNorm(decoder_dim)

        # Predict pixels for each patch
        self.decoder_pred = nn.Linear(
            decoder_dim,
            patch_size * patch_size * in_channels,
        )

    def forward(
        self,
        latent: Tensor,
        mask_indices: Tensor,
        num_patches: int,
    ) -> Tensor:
        """
        Args:
            latent: Encoded visible tokens (B, N_visible, encoder_dim)
            mask_indices: Indices of masked patches (B, N_masked)
            num_patches: Total number of patches (N_visible + N_masked)

        Returns:
            Reconstructed patches (B, num_patches, patch_size^2 * channels)
        """
        B = latent.shape[0]

        # Project to decoder dimension
        x = self.decoder_embed(latent)

        # Create mask tokens and concatenate
        mask_tokens = self.mask_token.expand(B, mask_indices.shape[1], -1)

        # Reconstruct full sequence (visible + masked, sorted by position)
        full_seq = torch.zeros(
            B, num_patches, x.shape[-1],
            device=x.device, dtype=x.dtype,
        )

        # Scatter visible tokens and mask tokens to their positions
        # This is a simplified version — in practice you'd use scatter
        # For now, concatenate and let position encoding handle ordering
        x = torch.cat([x, mask_tokens], dim=1)

        # Decode
        for blk in self.decoder_blocks:
            x = blk(x)

        x = self.decoder_norm(x)
        x = self.decoder_pred(x)

        return x


class ProjectionHead(nn.Module):
    """Projection head for contrastive learning.

    Projects features to a lower-dimensional space where contrastive
    loss is applied. Uses the standard 2-layer MLP architecture from
    SimCLR/BYOL.

    Architecture:
        Features → Linear → BN → ReLU → Linear → (L2 normalize)
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 2048,
        out_dim: int = 256,
        use_bn: bool = True,
    ):
        super().__init__()
        layers = [nn.Linear(in_features, hidden_dim)]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.extend([
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        ])
        self.proj = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Feature vector (B, in_features)
        Returns:
            Projected + L2-normalized embedding (B, out_dim)
        """
        x = self.proj(x)
        return F.normalize(x, dim=-1)


class PredictionHead(nn.Module):
    """Prediction head for BYOL-style contrastive learning.

    Asymmetric architecture applied only to the online network.
    Prevents representation collapse without requiring negative pairs.
    """

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 1024,
        out_dim: int = 256,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MultiTaskHead(nn.Module):
    """Multi-task head that manages multiple dataset-specific sub-heads.

    Routes features to the appropriate task head based on a task identifier.
    Used during multi-dataset training where each dataset has different
    label semantics.

    Example:
        head = MultiTaskHead(768)
        head.add_task("chestxray14", 14, task_type="multilabel")
        head.add_task("retinal_oct", 4, task_type="multiclass")

        # During training
        logits = head(features, task="chestxray14")
    """

    def __init__(self, in_features: int, dropout: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.dropout = dropout
        self.heads = nn.ModuleDict()
        self.task_types = {}

    def add_task(
        self,
        name: str,
        num_classes: int,
        task_type: str = "multiclass",
        hidden_dim: Optional[int] = None,
    ):
        """Register a new task head.

        Args:
            name: Task/dataset identifier
            num_classes: Number of classes for this task
            task_type: 'multilabel' or 'multiclass'
            hidden_dim: Optional hidden layer dimension
        """
        if task_type == "multilabel":
            head = MultiLabelHead(
                self.in_features, num_classes, hidden_dim, self.dropout
            )
        elif task_type == "multiclass":
            head = MultiClassHead(
                self.in_features, num_classes, hidden_dim, self.dropout
            )
        else:
            raise ValueError(f"Unknown task type: {task_type}")

        self.heads[name] = head
        self.task_types[name] = task_type

    def forward(self, x: Tensor, task: str) -> Tensor:
        """Forward through a specific task head.

        Args:
            x: Feature vector (B, in_features)
            task: Name of the task head to use

        Returns:
            Task-specific logits
        """
        if task not in self.heads:
            raise ValueError(
                f"Unknown task '{task}'. Available: {list(self.heads.keys())}"
            )
        return self.heads[task](x)

    def get_task_info(self) -> dict:
        """Return metadata about registered tasks."""
        return {
            name: {
                "type": self.task_types[name],
                "num_classes": head.num_classes
                if hasattr(head, "num_classes")
                else "unknown",
            }
            for name, head in self.heads.items()
        }
