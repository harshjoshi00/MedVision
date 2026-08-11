"""
BYOL (Bootstrap Your Own Latent) contrastive pretraining.

Self-supervised learning WITHOUT negative pairs. Uses:
- Online network: encoder + projector + predictor
- Target network: encoder + projector (momentum-updated)

The online network learns to predict the target network's
representations, while the target network is updated via
exponential moving average (EMA).

Advantages for medical imaging:
- No large batch sizes needed (unlike SimCLR)
- Works well with limited data diversity
- Learns rich, transferable features

Reference: Grill et al., "Bootstrap Your Own Latent" (NeurIPS 2020)
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from medvision.models.heads import PredictionHead, ProjectionHead
from medvision.models.medvit import MedViT
from medvision.utils.logging import get_logger

logger = get_logger(__name__)


class BYOLPretrainer(nn.Module):
    """BYOL pretraining wrapper for MedViT.

    Architecture:
        Image → Augment v1 ──→ Online Encoder → Projector → Predictor → z1
                                                                          ↓
                                            Loss: -cos_sim(z1, z2.detach())
                                                                          ↑
        Image → Augment v2 ──→ Target Encoder → Projector → z2 (stop grad)

    The target network is updated via EMA:
        θ_target = τ * θ_target + (1 - τ) * θ_online

    After pretraining, discard the projector/predictor and use the
    online encoder for downstream tasks.

    Example:
        backbone = MedViT(config="medvit_base", num_classes=0)
        byol = BYOLPretrainer(backbone)

        for crops in dataloader:
            loss = byol(crops["global_crops"][0], crops["global_crops"][1])
            loss.backward()
            optimizer.step()
            byol.update_target()
    """

    def __init__(
        self,
        encoder: MedViT,
        projection_dim: int = 256,
        projection_hidden_dim: int = 2048,
        prediction_hidden_dim: int = 1024,
        momentum: float = 0.996,
    ):
        super().__init__()
        self.momentum = momentum
        feature_dim = encoder.feature_dim

        # Online network
        self.online_encoder = encoder
        self.online_projector = ProjectionHead(
            in_features=feature_dim,
            hidden_dim=projection_hidden_dim,
            out_dim=projection_dim,
        )
        self.predictor = PredictionHead(
            in_dim=projection_dim,
            hidden_dim=prediction_hidden_dim,
            out_dim=projection_dim,
        )

        # Target network (EMA copy — no gradients)
        self.target_encoder = copy.deepcopy(encoder)
        self.target_projector = copy.deepcopy(self.online_projector)

        # Freeze target network
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target(self) -> None:
        """Update target network via exponential moving average.

        Call this AFTER each optimizer step.
        """
        for online_p, target_p in zip(
            self.online_encoder.parameters(),
            self.target_encoder.parameters(),
        ):
            target_p.data = (
                self.momentum * target_p.data + (1 - self.momentum) * online_p.data
            )

        for online_p, target_p in zip(
            self.online_projector.parameters(),
            self.target_projector.parameters(),
        ):
            target_p.data = (
                self.momentum * target_p.data + (1 - self.momentum) * online_p.data
            )

    def forward(self, view1: Tensor, view2: Tensor) -> Tensor:
        """Compute BYOL loss from two augmented views.

        Args:
            view1: First augmented view (B, C, H, W)
            view2: Second augmented view (B, C, H, W)

        Returns:
            BYOL loss (scalar) — negative cosine similarity
        """
        # Online network: view1 → prediction
        online_feat1 = self.online_encoder.forward_features(view1)
        online_proj1 = self.online_projector(online_feat1)
        online_pred1 = self.predictor(online_proj1)

        # Online network: view2 → prediction
        online_feat2 = self.online_encoder.forward_features(view2)
        online_proj2 = self.online_projector(online_feat2)
        online_pred2 = self.predictor(online_proj2)

        # Target network: both views (no gradients)
        with torch.no_grad():
            target_feat1 = self.target_encoder.forward_features(view1)
            target_proj1 = self.target_projector(target_feat1)

            target_feat2 = self.target_encoder.forward_features(view2)
            target_proj2 = self.target_projector(target_feat2)

        # BYOL loss: symmetrized
        loss1 = self._byol_loss(online_pred1, target_proj2.detach())
        loss2 = self._byol_loss(online_pred2, target_proj1.detach())

        return (loss1 + loss2) / 2

    @staticmethod
    def _byol_loss(pred: Tensor, target: Tensor) -> Tensor:
        """Negative cosine similarity loss."""
        pred = F.normalize(pred, dim=-1)
        target = F.normalize(target, dim=-1)
        return 2 - 2 * (pred * target).sum(dim=-1).mean()

    def get_encoder(self) -> MedViT:
        """Return the pretrained encoder (discard projector/predictor)."""
        return self.online_encoder
