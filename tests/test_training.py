"""
Tests for training infrastructure.

Tests loss functions, metrics, and basic training step.
"""

import unittest
import torch
import torch.nn as nn

from medvision.training.losses import (
    AsymmetricBCELoss,
    FocalLoss,
    MAEReconstructionLoss,
    NTXentLoss,
)
from medvision.evaluation.metrics import compute_medical_metrics


class TestLosses(unittest.TestCase):
    """Test loss functions."""

    def test_asymmetric_bce(self):
        loss_fn = AsymmetricBCELoss()
        logits = torch.randn(8, 14)
        targets = torch.randint(0, 2, (8, 14)).float()
        loss = loss_fn(logits, targets)
        self.assertEqual(loss.shape, ())
        self.assertGreaterEqual(loss.item(), 0)

    def test_focal_loss(self):
        loss_fn = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 9)
        targets = torch.randint(0, 9, (8,))
        loss = loss_fn(logits, targets)
        self.assertEqual(loss.shape, ())
        self.assertGreaterEqual(loss.item(), 0)

    def test_ntxent_loss(self):
        loss_fn = NTXentLoss(temperature=0.1)
        z1 = torch.randn(16, 128)
        z2 = torch.randn(16, 128)
        z1 = nn.functional.normalize(z1, dim=-1)
        z2 = nn.functional.normalize(z2, dim=-1)
        loss = loss_fn(z1, z2)
        self.assertEqual(loss.shape, ())
        self.assertGreater(loss.item(), 0)

    def test_mae_reconstruction_loss(self):
        loss_fn = MAEReconstructionLoss(patch_size=16)
        B, C, H, W = 2, 3, 224, 224
        p = 16
        N = (H // p) * (W // p)

        pred = torch.randn(B, N, p * p * C)
        target = torch.randn(B, C, H, W)
        mask = torch.ones(B, N)
        mask[:, :N // 4] = 0  # 75% masked

        loss = loss_fn(pred, target, mask)
        self.assertEqual(loss.shape, ())


class TestMetrics(unittest.TestCase):
    """Test medical metrics computation."""

    def test_multilabel_metrics(self):
        preds = torch.randn(100, 14)
        labels = torch.randint(0, 2, (100, 14)).float()
        metrics = compute_medical_metrics(preds, labels, task_type="multilabel")

        self.assertTrue("auroc_mean" in metrics or "f1_macro" in metrics)
        self.assertTrue("sensitivity_mean" in metrics)
        self.assertTrue("specificity_mean" in metrics)

    def test_multiclass_metrics(self):
        preds = torch.randn(100, 4)
        labels = torch.randint(0, 4, (100,))
        metrics = compute_medical_metrics(preds, labels, task_type="multiclass")

        self.assertTrue("accuracy" in metrics)
        self.assertTrue("f1_weighted" in metrics)
        self.assertTrue("cohen_kappa" in metrics)

    def test_binary_metrics(self):
        preds = torch.randn(100, 2)
        labels = torch.randint(0, 2, (100,))
        metrics = compute_medical_metrics(preds, labels, task_type="binary")

        self.assertTrue("accuracy" in metrics)
        self.assertTrue("f1" in metrics)
        self.assertTrue("specificity" in metrics)


if __name__ == "__main__":
    unittest.main()
