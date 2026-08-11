"""
Loss functions for medical image classification.

Includes losses designed for common medical imaging challenges:
- Severe class imbalance (AsymmetricBCE, FocalLoss)
- Multi-label with uncertainty (masked losses)
- Self-supervised objectives (NTXent, MAE reconstruction)
- Multi-task learning with uncertainty weighting
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class AsymmetricBCELoss(nn.Module):
    """Asymmetric Binary Cross-Entropy for multi-label classification.

    Applies different weights to positive and negative samples per class.
    Critical for chest X-ray datasets where negative samples vastly
    outnumber positives (e.g., Pneumothorax appears in <5% of images).

    Args:
        pos_weight: Weight for positive samples (>1 increases recall)
        neg_weight: Weight for negative samples (<1 decreases false positives)
        reduction: 'mean', 'sum', or 'none'
    """

    def __init__(
        self,
        pos_weight: Optional[Tensor] = None,
        neg_weight: float = 1.0,
        gamma_neg: float = 2.0,
        gamma_pos: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.pos_weight = pos_weight
        self.neg_weight = neg_weight
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Args:
            logits: Raw predictions (B, C) — before sigmoid
            targets: Ground truth (B, C) binary or (B,) class indices
        """
        if targets.ndim == 1:
            targets = F.one_hot(targets.long(), num_classes=logits.shape[1]).float()

        probs = torch.sigmoid(logits)
        pos_loss = -targets * torch.log(probs.clamp(min=1e-7))
        neg_loss = -(1 - targets) * torch.log((1 - probs).clamp(min=1e-7))

        # Asymmetric focusing
        if self.gamma_pos > 0:
            pos_loss = pos_loss * (1 - probs).pow(self.gamma_pos)
        if self.gamma_neg > 0:
            neg_loss = neg_loss * probs.pow(self.gamma_neg)

        # Apply class weights
        if self.pos_weight is not None:
            pos_weight = self.pos_weight.to(logits.device)
            pos_loss = pos_loss * pos_weight.unsqueeze(0)

        neg_loss = neg_loss * self.neg_weight

        loss = pos_loss + neg_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class FocalLoss(nn.Module):
    """Focal Loss for class-imbalanced multi-class classification.

    Down-weights easy examples and focuses training on hard misclassified
    samples. Especially useful for skin lesion (melanoma vs benign) and
    pathology datasets with long-tail distributions.

    Args:
        alpha: Class balancing weights (Tensor of shape [num_classes])
        gamma: Focusing parameter (higher = more focus on hard examples)
    """

    def __init__(
        self,
        alpha: Optional[Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Args:
            logits: Raw predictions (B, C)
            targets: Class indices (B,) [LongTensor] or multi-label binary matrix (B, C) [FloatTensor]
        """
        if targets.is_floating_point() or targets.ndim == 2:
            # Binary Focal Loss for multi-label classification
            bce_loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1 - probs) * (1 - targets)
            focal_weight = (1 - p_t).pow(self.gamma)
            loss = focal_weight * bce_loss

            if self.alpha is not None:
                alpha = self.alpha.to(logits.device)
                loss = alpha * loss
        else:
            # Multi-class Focal Loss
            ce_loss = F.cross_entropy(logits, targets, reduction="none")
            probs = torch.softmax(logits, dim=-1)
            p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

            focal_weight = (1 - p_t).pow(self.gamma)
            loss = focal_weight * ce_loss

            if self.alpha is not None:
                alpha = self.alpha.to(logits.device)
                alpha_t = alpha.gather(0, targets)
                loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class NTXentLoss(nn.Module):
    """Normalized Temperature-Scaled Cross-Entropy (NT-Xent) Loss.

    Used in SimCLR-style contrastive learning. Treats the two augmented
    views of the same image as positives and all other images in the
    batch as negatives.

    Args:
        temperature: Scaling temperature (lower = sharper distribution)
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: Tensor, z2: Tensor) -> Tensor:
        """
        Args:
            z1: Embeddings from view 1 (B, D) — L2-normalized
            z2: Embeddings from view 2 (B, D) — L2-normalized
        """
        B = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)  # (2B, D)

        # Cosine similarity matrix
        sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=-1)
        sim = sim / self.temperature  # (2B, 2B)

        # Mask out self-similarity
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, -1e9)

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B, device=z.device),
        ])

        loss = F.cross_entropy(sim, labels)
        return loss


class MAEReconstructionLoss(nn.Module):
    """Reconstruction loss for Masked Autoencoder pretraining.

    Computes MSE between predicted and actual pixel values,
    but ONLY on the masked patches (not the visible ones).
    This forces the model to understand image structure.
    """

    def __init__(self, norm_pix: bool = True, patch_size: int = 16):
        super().__init__()
        self.norm_pix = norm_pix
        self.patch_size = patch_size

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """
        Args:
            pred: Predicted patches (B, N, patch_size^2 * C)
            target: Original image (B, C, H, W)
            mask: Binary mask (B, N) — 1 = masked, 0 = visible
        """
        # Patchify target image
        p = self.patch_size
        B, C, H, W = target.shape
        h, w = H // p, W // p

        # Reshape to patches: (B, N, p*p*C)
        target = target.reshape(B, C, h, p, w, p)
        target = target.permute(0, 2, 4, 3, 5, 1).reshape(B, h * w, p * p * C)

        # Normalize target patches (per-patch normalization)
        if self.norm_pix:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6).sqrt()

        # MSE only on masked patches
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # Per-patch mean

        # Average over masked patches only
        loss = (loss * mask).sum() / mask.sum().clamp(min=1)

        return loss


class MultiTaskLoss(nn.Module):
    """Multi-task loss with learnable uncertainty weighting.

    Automatically balances the contribution of each task's loss
    using the homoscedastic uncertainty approach from
    Kendall et al., "Multi-Task Learning Using Uncertainty" (CVPR 2018).

    loss = Σ_t (1/(2σ_t²)) * L_t + log(σ_t)

    Args:
        task_names: List of task/dataset names
        loss_fns: Dict mapping task name → loss function
    """

    def __init__(
        self,
        task_names: list[str],
        loss_fns: Dict[str, nn.Module],
    ):
        super().__init__()
        self.task_names = task_names
        self.loss_fns = nn.ModuleDict(loss_fns)

        # Learnable log-variance for each task (initialized to 0 → weight=1)
        self.log_vars = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(1))
            for name in task_names
        })

    def forward(
        self,
        predictions: Dict[str, Tensor],
        targets: Dict[str, Tensor],
    ) -> Tuple[Tensor, Dict[str, float]]:
        """
        Args:
            predictions: {task_name: logits}
            targets: {task_name: labels}

        Returns:
            total_loss: Weighted sum of all task losses
            loss_dict: Individual task losses for logging
        """
        total_loss = torch.tensor(0.0, device=next(iter(predictions.values())).device)
        loss_dict = {}

        for name in self.task_names:
            if name not in predictions or name not in targets:
                continue

            task_loss = self.loss_fns[name](predictions[name], targets[name])
            log_var = self.log_vars[name]

            # Uncertainty-weighted loss
            precision = torch.exp(-log_var)
            weighted_loss = precision * task_loss + log_var

            total_loss = total_loss + weighted_loss
            loss_dict[f"loss/{name}"] = task_loss.item()
            loss_dict[f"weight/{name}"] = precision.item()

        loss_dict["loss/total"] = total_loss.item()
        return total_loss, loss_dict


# Import Tuple for type hints
from typing import Tuple
