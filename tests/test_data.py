"""
Tests for data transforms and pipelines.
"""

import numpy as np
import torch
import pytest

from medvision.data.transforms import MedicalTrainTransform, MedicalEvalTransform, SSLTransform


class TestTransforms:
    def test_train_transform(self):
        transform = MedicalTrainTransform(img_size=224)
        image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        output = transform(image)
        if isinstance(output, dict):
            output = output["image"]
        assert output.shape == (3, 224, 224)

    def test_eval_transform(self):
        transform = MedicalEvalTransform(img_size=224)
        image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        output = transform(image)
        if isinstance(output, dict):
            output = output["image"]
        assert output.shape == (3, 224, 224)

    def test_ssl_transform(self):
        transform = SSLTransform(img_size=224, local_crop_size=96, num_local_crops=4)
        image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        crops = transform(image)
        assert len(crops["global_crops"]) == 2
        assert len(crops["local_crops"]) == 4
        assert crops["global_crops"][0].shape == (3, 224, 224)
        assert crops["local_crops"][0].shape == (3, 96, 96)


class TestBrainMRIDataset:
    def test_brain_mri_info(self):
        from medvision.data.datasets.brain_mri import BrainMRIDataset, BRAIN_MRI_CLASSES
        dataset = BrainMRIDataset.__new__(BrainMRIDataset)
        assert dataset.info.name == "brain_mri"
        assert dataset.info.num_classes == 4
        assert dataset.info.class_names == BRAIN_MRI_CLASSES
        assert dataset.info.domain == "neuroimaging"

    def test_pipeline_brain_mri(self):
        from medvision.data.pipeline import UnifiedDataPipeline
        pipeline = UnifiedDataPipeline(
            datasets_config=[{"name": "brain_mri", "root": "./data/brain_mri"}],
            batch_size=4,
            num_workers=0,
        )
        loader = pipeline.get_train_loader()
        batch = next(iter(loader))
        images, labels = batch["image"], batch["label"]
        assert images.shape == (4, 3, 224, 224)
        assert labels.shape == (4,)

