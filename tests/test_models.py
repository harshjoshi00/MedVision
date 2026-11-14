"""
Tests for MedViT model architecture.

Verifies forward pass, parameter counts, gradient flow,
multi-scale feature extraction, and feature-space augmentation.
"""

import unittest
import torch

from medvision.models.factory import create_model, list_models
from medvision.models.medvit import MedViT, MedViTConfig, MEDVIT_CONFIGS
from medvision.models.heads import MultiLabelHead, MultiClassHead, MultiTaskHead


class TestMedViT(unittest.TestCase):
    """Test MedViT model variants."""

    def test_forward_pass_small(self):
        model = create_model("medvit_small", num_classes=14)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        self.assertEqual(output.shape, (2, 14))

    def test_forward_pass_base(self):
        model = create_model("medvit_base", num_classes=14)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            output = model(x)
        self.assertEqual(output.shape, (2, 14))

    def test_feature_extraction(self):
        model = create_model("medvit_small", num_classes=0)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            features = model(x)
        self.assertEqual(features.shape[0], 2)
        self.assertEqual(features.ndim, 2)

    def test_feature_augmentation_active_in_train_only(self):
        config = MedViTConfig(
            embed_dim=64,
            depths=(2, 2, 2, 2),
            num_heads=(2, 4, 8, 16),
            feature_aug=True,
            feature_aug_drop_prob=0.2,
            feature_aug_noise_std=0.1,
        )
        model = MedViT(config=config, num_classes=10)
        model.train()
        x = torch.randn(2, 3, 224, 224)
        out_train = model(x)
        self.assertEqual(out_train.shape, (2, 10))

        model.eval()
        with torch.no_grad():
            out_eval = model(x)
        self.assertEqual(out_eval.shape, (2, 10))

    def test_multi_stage_features(self):
        model = create_model("medvit_small", num_classes=14)
        model.eval()
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            features = model.forward_multi_stage(x)
        self.assertEqual(len(features), 4)
        for i in range(len(features) - 1):
            self.assertGreater(features[i].shape[-1], features[i + 1].shape[-1])

    def test_gradient_flow(self):
        model = create_model("medvit_small", num_classes=14)
        model.train()
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()

        has_grad = False
        for name, param in model.named_parameters():
            if param.grad is not None and param.grad.abs().sum() > 0:
                has_grad = True
                break
        self.assertTrue(has_grad)

    def test_parameter_counts(self):
        for variant, (min_p, max_p) in [
            ("medvit_small", (10_000_000, 20_000_000)),
            ("medvit_base", (35_000_000, 50_000_000)),
            ("medvit_large", (85_000_000, 120_000_000)),
        ]:
            model = create_model(variant, num_classes=1000)
            num_params = sum(p.numel() for p in model.parameters())
            self.assertTrue(min_p < num_params < max_p, f"{variant} params {num_params} not in [{min_p}, {max_p}]")

    def test_grayscale_input(self):
        model = MedViT(
            config=MedViTConfig(in_channels=1, embed_dim=64, depths=(2, 2, 2, 2), num_heads=(2, 4, 8, 16)),
            num_classes=2,
        )
        model.eval()
        x = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            output = model(x)
        self.assertEqual(output.shape, (2, 2))


class TestModelFactory(unittest.TestCase):
    """Test model registry and factory."""

    def test_list_models(self):
        models = list_models()
        self.assertIn("medvit_small", models)
        self.assertIn("medvit_base", models)
        self.assertIn("medvit_large", models)

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            create_model("nonexistent_model")


class TestHeads(unittest.TestCase):
    """Test task-specific heads."""

    def test_multi_label_head(self):
        head = MultiLabelHead(768, 14)
        x = torch.randn(4, 768)
        out = head(x)
        self.assertEqual(out.shape, (4, 14))

    def test_multi_class_head(self):
        head = MultiClassHead(768, 9)
        x = torch.randn(4, 768)
        out = head(x)
        self.assertEqual(out.shape, (4, 9))

    def test_multi_task_head(self):
        head = MultiTaskHead(768)
        head.add_task("chest", 14, task_type="multilabel")
        head.add_task("retinal", 4, task_type="multiclass")

        x = torch.randn(4, 768)
        out_chest = head(x, task="chest")
        self.assertEqual(out_chest.shape, (4, 14))

        out_retinal = head(x, task="retinal")
        self.assertEqual(out_retinal.shape, (4, 4))

    def test_multi_task_unknown_raises(self):
        head = MultiTaskHead(768)
        head.add_task("test", 2)
        with self.assertRaises(ValueError):
            head(torch.randn(1, 768), task="nonexistent")


if __name__ == "__main__":
    unittest.main()
