"""
Tests for MedViT model architecture.

Verifies forward pass, parameter counts, gradient flow,
and multi-scale feature extraction.
"""

import pytest
import torch

from medvision.models.factory import create_model, list_models
from medvision.models.medvit import MedViT, MedViTConfig, MEDVIT_CONFIGS
from medvision.models.heads import MultiLabelHead, MultiClassHead, MultiTaskHead


class TestMedViT:
    """Test MedViT model variants."""

    @pytest.mark.parametrize("variant", ["medvit_small", "medvit_base", "medvit_large"])
    def test_forward_pass(self, variant):
        """Test that forward pass produces correct output shape."""
        model = create_model(variant, num_classes=14)
        model.eval()

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(x)

        assert output.shape == (2, 14), f"Expected (2, 14), got {output.shape}"

    def test_feature_extraction(self):
        """Test feature extractor mode (no classification head)."""
        model = create_model("medvit_small", num_classes=0)
        model.eval()

        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            features = model(x)

        assert features.shape[0] == 2
        assert features.ndim == 2  # (B, feature_dim)

    def test_multi_stage_features(self):
        """Test multi-scale feature extraction for FPN/segmentation."""
        model = create_model("medvit_small", num_classes=14)
        model.eval()

        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            features = model.forward_multi_stage(x)

        assert len(features) == 4, "Should return features from 4 stages"
        # Check spatial dimensions decrease
        for i in range(len(features) - 1):
            assert features[i].shape[-1] > features[i + 1].shape[-1]

    def test_gradient_flow(self):
        """Test that gradients flow through the entire model."""
        model = create_model("medvit_small", num_classes=14)
        model.train()

        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()

        # Check gradients exist for key parameters
        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break

        assert has_grad, "No gradients found in model parameters"

    @pytest.mark.parametrize("variant,expected_range", [
        ("medvit_small", (10_000_000, 35_000_000)),
        ("medvit_base", (40_000_000, 80_000_000)),
        ("medvit_large", (80_000_000, 150_000_000)),
    ])
    def test_parameter_count(self, variant, expected_range):
        """Verify parameter counts are in expected ranges."""
        model = create_model(variant, num_classes=1000)
        num_params = sum(p.numel() for p in model.parameters())

        assert expected_range[0] < num_params < expected_range[1], (
            f"{variant}: {num_params/1e6:.1f}M params not in range "
            f"[{expected_range[0]/1e6:.0f}M, {expected_range[1]/1e6:.0f}M]"
        )

    def test_grayscale_input(self):
        """Test model with single-channel (grayscale) input."""
        model = MedViT(
            config=MedViTConfig(in_channels=1, embed_dim=64, depths=(2, 2, 2, 2), num_heads=(2, 4, 8, 16)),
            num_classes=2,
        )
        model.eval()

        x = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            output = model(x)

        assert output.shape == (2, 2)


class TestModelFactory:
    """Test model registry and factory."""

    def test_list_models(self):
        """Test that all built-in models are registered."""
        models = list_models()
        assert "medvit_small" in models
        assert "medvit_base" in models
        assert "medvit_large" in models

    def test_unknown_model_raises(self):
        """Test that requesting unknown model raises ValueError."""
        with pytest.raises(ValueError, match="Unknown model"):
            create_model("nonexistent_model")


class TestHeads:
    """Test task-specific heads."""

    def test_multi_label_head(self):
        head = MultiLabelHead(768, 14)
        x = torch.randn(4, 768)
        out = head(x)
        assert out.shape == (4, 14)

    def test_multi_class_head(self):
        head = MultiClassHead(768, 9)
        x = torch.randn(4, 768)
        out = head(x)
        assert out.shape == (4, 9)

    def test_multi_task_head(self):
        head = MultiTaskHead(768)
        head.add_task("chest", 14, task_type="multilabel")
        head.add_task("retinal", 4, task_type="multiclass")

        x = torch.randn(4, 768)

        out_chest = head(x, task="chest")
        assert out_chest.shape == (4, 14)

        out_retinal = head(x, task="retinal")
        assert out_retinal.shape == (4, 4)

    def test_multi_task_unknown_raises(self):
        head = MultiTaskHead(768)
        head.add_task("test", 2)

        with pytest.raises(ValueError, match="Unknown task"):
            head(torch.randn(1, 768), task="nonexistent")
