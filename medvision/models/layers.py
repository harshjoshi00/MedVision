"""
Custom layers for MedViT architecture.

Implements the fundamental building blocks:
- ConvStem: Overlapping convolutional patch embedding
- ConvBlock: Efficient local feature extraction with squeeze-excitation
- TransformerBlock: Multi-head self-attention with relative position bias
- HybridBlock: Fused conv + attention with learnable gating
- Downsampling: Patch merging between stages
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Utility Layers
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Stochastic depth (drop path) regularization.

    Drops entire residual branches during training to improve generalization.
    Equivalent to timm's DropPath but self-contained.
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        # Create random tensor with shape (batch, 1, 1, ...) for broadcasting
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor_(random_tensor + keep_prob)
        return x.div(keep_prob) * random_tensor

    def extra_repr(self) -> str:
        return f"drop_prob={self.drop_prob:.3f}"


class LayerNorm2d(nn.Module):
    """LayerNorm for channels-first (B, C, H, W) tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


# ---------------------------------------------------------------------------
# Convolutional Stem — replaces aggressive patchification
# ---------------------------------------------------------------------------

class ConvStem(nn.Module):
    """Convolutional stem for progressive downsampling.

    Instead of a single large-stride patch embedding (e.g., 16×16),
    we use a series of 3×3 convolutions with stride 2 for better
    preservation of local structure — critical for medical images
    where fine-grained detail matters.

    Input:  (B, 3, H, W)  — e.g., (B, 3, 224, 224)
    Output: (B, embed_dim, H/4, W/4) — e.g., (B, 96, 56, 56)
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 96,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            # Stage 1: 3 -> embed_dim//2, stride 2
            nn.Conv2d(in_channels, embed_dim // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            # Stage 2: embed_dim//2 -> embed_dim, stride 2
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


# ---------------------------------------------------------------------------
# Squeeze-Excitation (Channel Attention)
# ---------------------------------------------------------------------------

class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel recalibration.

    Adaptively weights channel features based on global information —
    particularly useful in medical imaging where certain frequency
    bands carry more diagnostic information.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid_channels = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid_channels, bias=False),
            nn.GELU(),
            nn.Linear(mid_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        scale = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale


# ---------------------------------------------------------------------------
# Convolutional Block — Stage 1-2 building block
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Efficient convolutional block with depthwise separable convolutions.

    Architecture:
        Input → DWConv → BN → GELU → PWConv (expand) → GELU → PWConv (project)
        + SqueezeExcitation + DropPath residual

    This captures local spatial patterns (edges, textures, anatomical
    boundaries) efficiently with strong inductive bias — essential for
    medical images where training data may be limited.
    """

    def __init__(
        self,
        dim: int,
        expand_ratio: float = 4.0,
        drop_path: float = 0.0,
        se_reduction: int = 4,
    ):
        super().__init__()
        hidden_dim = int(dim * expand_ratio)

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)
        self.se = SqueezeExcitation(dim, reduction=se_reduction)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.se(x)
        x = shortcut + self.drop_path(x)
        return x


# ---------------------------------------------------------------------------
# Multi-Head Self-Attention with Relative Position Bias
# ---------------------------------------------------------------------------

class RelativePositionBias(nn.Module):
    """Learnable relative position bias for self-attention.

    Encodes spatial relationships between patches — important for
    medical images where anatomical position is diagnostically relevant
    (e.g., cardiomegaly = heart position, pneumothorax = lung apex).
    """

    def __init__(self, num_heads: int, max_size: int = 56):
        super().__init__()
        self.num_heads = num_heads
        self.max_size = max_size

        # Relative position bias table
        # (2*max_size - 1) * (2*max_size - 1) possible relative positions
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * max_size - 1) * (2 * max_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Pre-compute relative position index
        coords_h = torch.arange(max_size)
        coords_w = torch.arange(max_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, H, W)
        coords_flatten = torch.flatten(coords, 1)  # (2, H*W)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += max_size - 1
        relative_coords[:, :, 1] += max_size - 1
        relative_coords[:, :, 0] *= 2 * max_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self, seq_len: int) -> Tensor:
        """Returns bias of shape (num_heads, seq_len, seq_len)."""
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index[:seq_len, :seq_len].view(-1)
        ].view(seq_len, seq_len, -1)
        return relative_position_bias.permute(2, 0, 1).contiguous()


class Attention(nn.Module):
    """Multi-head self-attention with optional relative position bias.

    Supports both spatial (2D feature map flattened) and sequence inputs.
    Uses scaled dot-product attention with flash attention when available.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_rel_pos: bool = True,
        max_size: int = 56,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rel_pos_bias = (
            RelativePositionBias(num_heads, max_size) if use_rel_pos else None
        )

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # Each: (B, heads, N, head_dim)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Add relative position bias
        if self.rel_pos_bias is not None:
            attn = attn + self.rel_pos_bias(N).unsqueeze(0)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------------------------------------
# Feed-Forward Network (MLP)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Two-layer MLP with GELU activation and dropout."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ):
        super().__init__()
        hidden_features = hidden_features or int(in_features * 4)
        out_features = out_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


# ---------------------------------------------------------------------------
# Transformer Block — Stage 3-4 building block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Standard Vision Transformer block with pre-norm.

    Architecture:
        Input → LayerNorm → MHSA → DropPath → Residual
              → LayerNorm → MLP  → DropPath → Residual

    Captures global context across the entire image — essential for
    understanding holistic patterns like organ shape, bilateral symmetry,
    and spatial relationships between findings.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        use_rel_pos: bool = True,
        max_size: int = 56,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_rel_pos=use_rel_pos,
            max_size=max_size,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            drop=drop,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Hybrid Block — combines Conv and Attention
# ---------------------------------------------------------------------------

class HybridBlock(nn.Module):
    """Hybrid block combining convolutional and attention branches.

    Uses a learnable gating mechanism to fuse local (conv) and global
    (attention) features. This is the key innovation in MedViT — medical
    images benefit from BOTH strong local inductive bias (organ boundaries,
    lesion textures) AND global context (anatomical relationships).

    Architecture:
        Input ──┬── Conv Branch  ──┐
                │                   ├── Gated Fusion → Output
                └── Attn Branch  ──┘
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        use_rel_pos: bool = True,
        max_size: int = 28,
    ):
        super().__init__()

        # Conv branch (operates on spatial 2D)
        self.conv_branch = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

        # Attention branch (operates on flattened sequence)
        self.norm = nn.LayerNorm(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            use_rel_pos=use_rel_pos,
            max_size=max_size,
        )

        # Gating — learnable parameter to balance conv vs attention
        self.gate = nn.Parameter(torch.tensor(0.5))

        # Shared MLP after fusion
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, hidden_features=int(dim * mlp_ratio))
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, H, W) spatial tensor
        Returns:
            (B, C, H, W) spatial tensor
        """
        B, C, H, W = x.shape
        shortcut = x

        # Conv branch: keep in spatial format
        conv_out = self.conv_branch(x)

        # Attention branch: flatten to sequence
        x_seq = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x_seq = self.attn(self.norm(x_seq))
        attn_out = x_seq.transpose(1, 2).reshape(B, C, H, W)

        # Gated fusion
        gate = torch.sigmoid(self.gate)
        fused = gate * conv_out + (1 - gate) * attn_out
        x = shortcut + self.drop_path(fused)

        # MLP (in sequence format for LayerNorm compatibility)
        x_seq = x.flatten(2).transpose(1, 2)
        x_seq = x_seq + self.drop_path(self.mlp(self.norm2(x_seq)))
        x = x_seq.transpose(1, 2).reshape(B, C, H, W)

        return x


# ---------------------------------------------------------------------------
# Downsampling (Patch Merging between stages)
# ---------------------------------------------------------------------------

class PatchMerging(nn.Module):
    """Patch merging for spatial downsampling between stages.

    Reduces spatial dimensions by 2× while doubling channel dimensions,
    similar to strided convolution but preserves more information by
    concatenating neighboring patches before projection.

    Input:  (B, C, H, W)
    Output: (B, 2*C, H/2, W/2)
    """

    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2, bias=False)
        self.norm = nn.BatchNorm2d(dim * 2)

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduction(x)
        x = self.norm(x)
        return x
