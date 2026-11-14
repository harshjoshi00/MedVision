"""
Tests for data transforms and pipelines.
"""

import unittest
import numpy as np
import torch

from medvision.data.transforms import MedicalTrainTransform, MedicalEvalTransform, SSLTransform


class TestTransforms(unittest.TestCase):
    def test_train_transform(self):
        transform = MedicalTrainTransform(img_size=224)
        image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        output = transform(image)
        if isinstance(output, dict):
            output = output["image"]
        self.assertEqual(output.shape, (3, 224, 224))

    def test_eval_transform(self):
        transform = MedicalEvalTransform(img_size=224)
        image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        output = transform(image)
        if isinstance(output, dict):
            output = output["image"]
        self.assertEqual(output.shape, (3, 224, 224))

    def test_ssl_transform(self):
        transform = SSLTransform(img_size=224, local_crop_size=96, num_local_crops=4)
        image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)
        crops = transform(image)
        self.assertEqual(len(crops["global_crops"]), 2)
        self.assertEqual(len(crops["local_crops"]), 4)
        self.assertEqual(crops["global_crops"][0].shape, (3, 224, 224))
        self.assertEqual(crops["local_crops"][0].shape, (3, 96, 96))


class TestBrainMRIDataset(unittest.TestCase):
    def test_brain_mri_info(self):
        from medvision.data.datasets.brain_mri import BrainMRIDataset, BRAIN_MRI_CLASSES
        dataset = BrainMRIDataset.__new__(BrainMRIDataset)
        self.assertEqual(dataset.info.name, "brain_mri")
        self.assertEqual(dataset.info.num_classes, 4)
        self.assertEqual(dataset.info.class_names, BRAIN_MRI_CLASSES)
        self.assertEqual(dataset.info.domain, "neuroimaging")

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
        self.assertEqual(images.shape, (4, 3, 224, 224))
        self.assertEqual(labels.shape, (4,))


if __name__ == "__main__":
    unittest.main()

