"""
MedViT: Medical Vision Transformer
====================================

A CNN-Transformer hybrid architecture designed for robust medical image
understanding across multiple clinical domains.

Architecture Overview:
    Stage 1 (Conv):        Local features — edges, textures, boundaries
    Stage 2 (Hybrid):      Local + regional — lesion patterns, organ parts
    Stage 3 (Transformer): Global context — organ relationships, symmetry
    Stage 4 (Transformer): Deep global — holistic diagnostic reasoning

Three variants:
    MedViT-S (Small):  25M params — efficient for single-GPU / edge deployment
    MedViT-B (Base):   60M params — balanced performance/efficiency
    MedViT-L (Large): 110M params — maximum accuracy for research

References:
    - MedViT (Nejati et al.): CNN-Transformer hybrid for medical imaging
    - Swin Transformer: Hierarchical vision transformer
    - ConvNeXt: Modernized convolutional networks
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from medvision.models.layers import (
    ConvBlock,
    ConvStem,
    DropPath,
    HybridBlock,
    PatchMerging,
    TransformerBlock,
)


# ---------------------------------------------------------------------------
# Model configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class MedViTConfig:
    """Configuration for MedViT model variants.

    Attributes:
        embed_dim:      Base embedding dimension (doubled at each stage)
        depths:         Number of blocks at each of the 4 stages
        num_heads:      Number of attention heads at each stage
        in_channels:    Input image channels (3 for RGB, 1 for grayscale)
        img_size:       Expected input resolution
        mlp_ratio:      MLP hidden dim expansion ratio
        drop_rate:      Dropout rate for classifier
        drop_path_rate: Stochastic depth rate (max)
        use_rel_pos:    Use relative position bias in attention
        se_reduction:   Squeeze-excitation reduction ratio
    """

    embed_dim: int = 96
    depths: Tuple[int, ...] = (3, 4, 8, 3)
    num_heads: Tuple[int, ...] = (3, 6, 12, 24)
    in_channels: int = 3
    img_size: int = 224
    mlp_ratio: float = 4.0
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    use_rel_pos: bool = True
    se_reduction: int = 4
    feature_aug: bool = False
    feature_aug_drop_prob: float = 0.1
    feature_aug_noise_std: float = 0.05

    def __post_init__(self):
        assert len(self.depths) == 4, "MedViT requires exactly 4 stages"
        assert len(self.num_heads) == 4, "num_heads must be specified for all 4 stages"


# Pre-defined configurations
MEDVIT_CONFIGS = {
    "medvit_small": MedViTConfig(
        embed_dim=64,
        depths=(2, 3, 6, 2),
        num_heads=(2, 4, 8, 16),
        drop_path_rate=0.1,
    ),
    "medvit_base": MedViTConfig(
        embed_dim=96,
        depths=(3, 4, 8, 3),
        num_heads=(3, 6, 12, 24),
        drop_path_rate=0.2,
    ),
    "medvit_large": MedViTConfig(
        embed_dim=128,
        depths=(3, 6, 12, 4),
        num_heads=(4, 8, 16, 32),
        drop_path_rate=0.3,
    ),
}


# ---------------------------------------------------------------------------
# MedViT Model
# ---------------------------------------------------------------------------

class MedViT(nn.Module):
    """MedViT: Medical Vision Transformer.

    A hierarchical CNN-Transformer hybrid that processes medical images
    through 4 stages of increasing receptive field:

        Input (B, C, 224, 224)
          │
          ▼
        ConvStem → (B, D, 56, 56)     # 4× downsample
          │
          ▼
        Stage 1: ConvBlocks             # Local features
          │
          ▼  PatchMerging → (B, 2D, 28, 28)
        Stage 2: HybridBlocks           # Local + Global fusion
          │
          ▼  PatchMerging → (B, 4D, 14, 14)
        Stage 3: TransformerBlocks      # Global attention
          │
          ▼  PatchMerging → (B, 8D, 7, 7)
        Stage 4: TransformerBlocks      # Deep global reasoning
          │
          ▼
        Global Average Pool → (B, 8D)
          │
          ▼
        Classification Head → (B, num_classes)

    Args:
        config: MedViTConfig or string name of preset config
        num_classes: Number of output classes (0 = feature extractor only)
    """

    def __init__(
        self,
        config: Union[MedViTConfig, str] = "medvit_base",
        num_classes: int = 1000,
    ):
        super().__init__()

        # Resolve config
        if isinstance(config, str):
            if config not in MEDVIT_CONFIGS:
                raise ValueError(
                    f"Unknown config '{config}'. Available: {list(MEDVIT_CONFIGS.keys())}"
                )
            config = MEDVIT_CONFIGS[config]

        self.config = config
        self._num_classes = num_classes

        # Compute dimensions at each stage
        dims = [
            config.embed_dim,           # Stage 1
            config.embed_dim * 2,       # Stage 2
            config.embed_dim * 4,       # Stage 3
            config.embed_dim * 8,       # Stage 4
        ]
        self.dims = dims

        # Compute spatial sizes at each stage (assuming 224 input)
        spatial_sizes = [
            config.img_size // 4,   # After ConvStem: 56
            config.img_size // 8,   # After PatchMerge 1: 28
            config.img_size // 16,  # After PatchMerge 2: 14
            config.img_size // 32,  # After PatchMerge 3: 7
        ]

        # Stochastic depth schedule (linearly increasing)
        total_blocks = sum(config.depths)
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, total_blocks)]
        dpr_idx = 0

        # ── Convolutional Stem ──
        self.stem = ConvStem(
            in_channels=config.in_channels,
            embed_dim=dims[0],
        )

        # ── Stage 1: Convolutional Blocks ──
        stage1_blocks = []
        for i in range(config.depths[0]):
            stage1_blocks.append(
                ConvBlock(
                    dim=dims[0],
                    expand_ratio=config.mlp_ratio,
                    drop_path=dpr[dpr_idx],
                    se_reduction=config.se_reduction,
                )
            )
            dpr_idx += 1
        self.stage1 = nn.Sequential(*stage1_blocks)
        self.downsample1 = PatchMerging(dims[0])

        # ── Stage 2: Hybrid Blocks ──
        stage2_blocks = []
        for i in range(config.depths[1]):
            stage2_blocks.append(
                HybridBlock(
                    dim=dims[1],
                    num_heads=config.num_heads[1],
                    mlp_ratio=config.mlp_ratio,
                    drop_path=dpr[dpr_idx],
                    use_rel_pos=config.use_rel_pos,
                    max_size=spatial_sizes[1],
                )
            )
            dpr_idx += 1
        self.stage2 = nn.Sequential(*stage2_blocks)
        self.downsample2 = PatchMerging(dims[1])

        # ── Stage 3: Transformer Blocks ──
        stage3_blocks = []
        for i in range(config.depths[2]):
            stage3_blocks.append(
                TransformerBlock(
                    dim=dims[2],
                    num_heads=config.num_heads[2],
                    mlp_ratio=config.mlp_ratio,
                    drop_path=dpr[dpr_idx],
                    use_rel_pos=config.use_rel_pos,
                    max_size=spatial_sizes[2],
                )
            )
            dpr_idx += 1
        self.stage3 = nn.ModuleList(stage3_blocks)
        self.downsample3 = PatchMerging(dims[2])

        # ── Stage 4: Transformer Blocks ──
        stage4_blocks = []
        for i in range(config.depths[3]):
            stage4_blocks.append(
                TransformerBlock(
                    dim=dims[3],
                    num_heads=config.num_heads[3],
                    mlp_ratio=config.mlp_ratio,
                    drop_path=dpr[dpr_idx],
                    use_rel_pos=config.use_rel_pos,
                    max_size=spatial_sizes[3],
                )
            )
            dpr_idx += 1
        self.stage4 = nn.ModuleList(stage4_blocks)

        # ── Head ──
        self.norm = nn.LayerNorm(dims[3])
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        if num_classes > 0:
            self.head = nn.Sequential(
                nn.Dropout(config.drop_rate),
                nn.Linear(dims[3], num_classes),
            )
        else:
            self.head = nn.Identity()

        # Feature-space augmentation configuration
        self.feature_aug = getattr(config, "feature_aug", False)
        self.feature_aug_drop_prob = getattr(config, "feature_aug_drop_prob", 0.1)
        self.feature_aug_noise_std = getattr(config, "feature_aug_noise_std", 0.05)

        # Initialize weights
        self.apply(self._init_weights)

    def apply_feature_augmentation(self, x: Tensor) -> Tensor:
        """Feature-space stochastic perturbation during training.

        Applies sub-manifold channel dropout and isotropic Gaussian jitter
        to improve generalization across medical disease distributions.
        Only active during training (`self.training == True`).

        Mathematical formulation:
            m ~ Bernoulli(1 - p_drop)
            eps ~ Normal(0, sigma^2)
            z_aug = (z * m / (1 - p_drop)) * (1 + eps)
        """
        if not self.training or not self.feature_aug:
            return x

        if self.feature_aug_drop_prob > 0:
            mask = (torch.rand_like(x) > self.feature_aug_drop_prob).float()
            x = x * mask / (1.0 - self.feature_aug_drop_prob)
        if self.feature_aug_noise_std > 0:
            noise = torch.randn_like(x) * self.feature_aug_noise_std
            x = x * (1.0 + noise)
        return x

    def _init_weights(self, m: nn.Module):
        """Initialize model parameters following best practices for ViTs."""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    @property
    def feature_dim(self) -> int:
        """Return the dimension of the final feature representation."""
        return self.dims[3]

    @property
    def num_classes(self) -> int:
        """Return the number of output classes."""
        if isinstance(self.head, nn.Sequential):
            return self.head[-1].out_features
        elif isinstance(self.head, nn.Linear):
            return self.head.out_features
        return 0

    def get_stage_dims(self) -> List[int]:
        """Return feature dimensions at each stage (useful for FPN/UNet decoders)."""
        return list(self.dims)

    def forward_features(self, x: Tensor) -> Tensor:
        """Extract features without classification head.

        Args:
            x: Input images (B, C, H, W)

        Returns:
            Feature vector (B, feature_dim)
        """
        # Stem: (B, 3, 224, 224) → (B, D, 56, 56)
        x = self.stem(x)

        # Stage 1: Conv blocks — local features
        x = self.stage1(x)  # (B, D, 56, 56)
        x = self.downsample1(x)  # (B, 2D, 28, 28)

        # Stage 2: Hybrid blocks — local + global
        x = self.stage2(x)  # (B, 2D, 28, 28)
        x = self.downsample2(x)  # (B, 4D, 14, 14)

        # Stage 3: Transformer blocks — global attention
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H*W, C) = (B, 196, 4D)
        for blk in self.stage3:
            x = blk(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)  # Back to spatial
        x = self.downsample3(x)  # (B, 8D, 7, 7)

        # Stage 4: Transformer blocks — deep global reasoning
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, 49, 8D)
        for blk in self.stage4:
            x = blk(x)

        # Global average pooling
        x = self.norm(x)  # (B, 49, 8D)
        x = x.transpose(1, 2)  # (B, 8D, 49)
        x = self.avgpool(x).squeeze(-1)  # (B, 8D)

        # Feature-space augmentation (active only during training)
        x = self.apply_feature_augmentation(x)

        return x

    def forward_multi_stage(self, x: Tensor) -> List[Tensor]:
        """Extract multi-scale features from all stages.

        Useful for dense prediction tasks (segmentation, detection)
        or for building Feature Pyramid Networks.

        Returns:
            List of feature maps: [(B, D, 56, 56), (B, 2D, 28, 28),
                                    (B, 4D, 14, 14), (B, 8D, 7, 7)]
        """
        features = []

        x = self.stem(x)
        x = self.stage1(x)
        features.append(x)  # Stage 1 features

        x = self.downsample1(x)
        x = self.stage2(x)
        features.append(x)  # Stage 2 features

        x = self.downsample2(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        for blk in self.stage3:
            x = blk(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        features.append(x)  # Stage 3 features

        x = self.downsample3(x)
        B, C, H, W = x.shape
        x_seq = x.flatten(2).transpose(1, 2)
        for blk in self.stage4:
            x_seq = blk(x_seq)
        x = x_seq.transpose(1, 2).reshape(B, C, H, W)
        features.append(x)  # Stage 4 features

        return features

    def forward(self, x: Tensor) -> Tensor:
        """Full forward pass: features → classification.

        Args:
            x: Input images (B, C, H, W)

        Returns:
            Logits (B, num_classes) or features (B, feature_dim)
        """
        x = self.forward_features(x)
        x = self.head(x)
        return x

    def get_num_params(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        params = self.get_num_params() / 1e6
        return (
            f"MedViT(\n"
            f"  embed_dim={self.config.embed_dim},\n"
            f"  depths={self.config.depths},\n"
            f"  num_heads={self.config.num_heads},\n"
            f"  num_classes={self.num_classes},\n"
            f"  params={params:.1f}M\n"
            f")"
        )


# ---------------------------------------------------------------------------
# Convenience constructors
# ---------------------------------------------------------------------------

def medvit_small(num_classes: int = 1000, **kwargs) -> MedViT:
    """Create MedViT-Small (25M params)."""
    config = MedViTConfig(**{**MEDVIT_CONFIGS["medvit_small"].__dict__, **kwargs})
    return MedViT(config=config, num_classes=num_classes)


def medvit_base(num_classes: int = 1000, **kwargs) -> MedViT:
    """Create MedViT-Base (60M params)."""
    config = MedViTConfig(**{**MEDVIT_CONFIGS["medvit_base"].__dict__, **kwargs})
    return MedViT(config=config, num_classes=num_classes)


def medvit_large(num_classes: int = 1000, **kwargs) -> MedViT:
    """Create MedViT-Large (110M params)."""
    config = MedViTConfig(**{**MEDVIT_CONFIGS["medvit_large"].__dict__, **kwargs})
    return MedViT(config=config, num_classes=num_classes)
