"""
Unified data pipeline for multi-dataset training.

Composes multiple MedicalImageDatasets into a single training stream
with balanced sampling, distributed batching, and efficient prefetching.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from medvision.data.datasets.base import MedicalImageDataset
from medvision.data.sampler import MultiDatasetBalancedSampler
from medvision.data.transforms import MedicalEvalTransform, MedicalTrainTransform
from medvision.utils.logging import get_logger

logger = get_logger(__name__)


class UnifiedDataPipeline:
    """Manages multi-dataset loading for training and evaluation.

    Creates DataLoaders with:
        - Balanced sampling across datasets (training)
        - Standard sequential loading (evaluation)
        - Distributed-aware batching
        - Prefetching with multiple workers
        - Automatic transform application

    Example:
        pipeline = UnifiedDataPipeline(
            datasets_config=[
                {"name": "chestxray14", "root": "/data/chestxray14"},
                {"name": "retinal_oct", "root": "/data/retinal_oct"},
            ],
            batch_size=64,
        )
        train_loader = pipeline.get_train_loader()
        val_loaders = pipeline.get_val_loaders()
    """

    # Registry of available datasets (populated by imports)
    DATASET_CLASSES = {
        "dummy": "medvision.data.datasets.dummy.DummyMedicalDataset",
        "brain_mri": "medvision.data.datasets.brain_mri.BrainMRIDataset",
        "chestxray14": "medvision.data.datasets.chestxray14.ChestXray14Dataset",
        "chexpert": "medvision.data.datasets.chexpert.CheXpertDataset",
        "vindr_cxr": "medvision.data.datasets.vindr_cxr.VinDrCXRDataset",
        "rsna_pneumonia": "medvision.data.datasets.rsna_pneumonia.RSNAPneumoniaDataset",
        "retinal_oct": "medvision.data.datasets.retinal_oct.RetinalOCTDataset",
        "isic_skin": "medvision.data.datasets.isic_skin.ISICSkinDataset",
        "pathmnist": "medvision.data.datasets.pathmnist.PathMNISTDataset",
    }

    def __init__(
        self,
        datasets_config: List[Dict[str, Any]],
        batch_size: int = 32,
        num_workers: int = 4,
        img_size: int = 224,
        pin_memory: bool = True,
        rank: int = 0,
        world_size: int = 1,
        train_transform: Optional[Callable] = None,
        eval_transform: Optional[Callable] = None,
    ):
        """
        Args:
            datasets_config: List of dicts with "name" and "root" keys
            batch_size: Batch size per GPU
            num_workers: DataLoader workers
            img_size: Image resize target
            pin_memory: Pin memory for GPU transfer
            rank: Distributed rank
            world_size: Distributed world size
            train_transform: Custom training transform (uses default if None)
            eval_transform: Custom eval transform (uses default if None)
        """
        self.datasets_config = datasets_config
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.img_size = img_size
        self.pin_memory = pin_memory
        self.rank = rank
        self.world_size = world_size

        # Default transforms
        self.train_transform = train_transform or MedicalTrainTransform(img_size=img_size)
        self.eval_transform = eval_transform or MedicalEvalTransform(img_size=img_size)

        # Load datasets
        self._train_datasets: List[MedicalImageDataset] = []
        self._val_datasets: Dict[str, MedicalImageDataset] = {}
        self._test_datasets: Dict[str, MedicalImageDataset] = {}

        self._load_datasets()

    def _import_dataset_class(self, name: str):
        """Dynamically import a dataset class by name."""
        if name not in self.DATASET_CLASSES:
            raise ValueError(
                f"Unknown dataset '{name}'. "
                f"Available: {list(self.DATASET_CLASSES.keys())}"
            )

        module_path = self.DATASET_CLASSES[name]
        module_name, class_name = module_path.rsplit(".", 1)

        import importlib
        module = importlib.import_module(module_name)
        return getattr(module, class_name)

    def _load_datasets(self) -> None:
        """Initialize all configured datasets."""
        for ds_config in self.datasets_config:
            name = ds_config["name"]
            root = ds_config["root"]
            extra_kwargs = {
                k: v for k, v in ds_config.items()
                if k not in ("name", "root")
            }

            dataset_cls = self._import_dataset_class(name)

            try:
                # Training split
                train_ds = dataset_cls(
                    root=root,
                    split="train",
                    transform=self.train_transform,
                    target_size=(self.img_size, self.img_size),
                    **extra_kwargs,
                )
                self._train_datasets.append(train_ds)
                logger.info(
                    f"Loaded {name} train: {len(train_ds)} samples, "
                    f"task={train_ds.info.task_type}, classes={train_ds.info.num_classes}"
                )

                # Validation split
                val_ds = dataset_cls(
                    root=root,
                    split="val",
                    transform=self.eval_transform,
                    target_size=(self.img_size, self.img_size),
                    **extra_kwargs,
                )
                self._val_datasets[name] = val_ds
                logger.info(f"Loaded {name} val: {len(val_ds)} samples")

            except FileNotFoundError as e:
                logger.warning(f"Skipping dataset '{name}': {e}")

        if not self._train_datasets:
            target_num_classes = 14
            target_task_type = "multiclass"
            if self.datasets_config:
                target_ds_name = self.datasets_config[0].get("name", "")
                if target_ds_name == "retinal_oct" or target_ds_name == "brain_mri":
                    target_num_classes = 4
                    target_task_type = "multiclass"
                elif target_ds_name == "isic_skin":
                    target_num_classes = 8
                    target_task_type = "multiclass"
                elif target_ds_name == "pathmnist":
                    target_num_classes = 9
                    target_task_type = "multiclass"
                elif "chestxray" in target_ds_name or "chexpert" in target_ds_name or "vindr" in target_ds_name:
                    target_num_classes = 14
                    target_task_type = "multilabel"

            logger.info(
                f"No raw dataset files found on disk for {self.datasets_config}. "
                f"Initializing synthetic dataset ({target_num_classes} classes, task={target_task_type})..."
            )
            dummy_cls = self._import_dataset_class("dummy")
            dummy_train = dummy_cls(
                root="./data/dummy",
                split="train",
                transform=self.train_transform,
                target_size=(self.img_size, self.img_size),
                num_samples=400,
                num_classes=target_num_classes,
                task_type=target_task_type,
            )
            self._train_datasets.append(dummy_train)

            dummy_val = dummy_cls(
                root="./data/dummy",
                split="val",
                transform=self.eval_transform,
                target_size=(self.img_size, self.img_size),
                num_samples=100,
                num_classes=target_num_classes,
                task_type=target_task_type,
            )
            self._val_datasets["synthetic"] = dummy_val

    def get_train_loader(
        self,
        samples_per_dataset: Optional[int] = None,
    ) -> DataLoader:
        """Create a balanced training DataLoader across all datasets.

        Args:
            samples_per_dataset: Override samples per dataset per epoch

        Returns:
            DataLoader with balanced multi-dataset sampling
        """
        if not self._train_datasets:
            raise RuntimeError("No training datasets loaded!")

        # Concatenate all training datasets
        concat_dataset = ConcatDataset(self._train_datasets)

        # Create balanced sampler
        dataset_sizes = [len(ds) for ds in self._train_datasets]
        sampler = MultiDatasetBalancedSampler(
            dataset_sizes=dataset_sizes,
            samples_per_dataset=samples_per_dataset,
            shuffle=True,
            rank=self.rank,
            world_size=self.world_size,
        )

        loader = DataLoader(
            concat_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=True,
            persistent_workers=self.num_workers > 0,
        )

        total_samples = sum(dataset_sizes)
        logger.info(
            f"Train loader: {len(self._train_datasets)} datasets, "
            f"{total_samples} total samples, "
            f"batch_size={self.batch_size}"
        )

        return loader

    def get_val_loaders(self) -> Dict[str, DataLoader]:
        """Create per-dataset validation DataLoaders.

        Returns:
            Dict mapping dataset name → DataLoader
        """
        loaders = {}
        for name, dataset in self._val_datasets.items():
            loaders[name] = DataLoader(
                dataset,
                batch_size=self.batch_size * 2,  # Can use larger batch for eval
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=False,
            )
        return loaders

    def get_test_loaders(self) -> Dict[str, DataLoader]:
        """Create per-dataset test DataLoaders."""
        loaders = {}
        for name, dataset in self._test_datasets.items():
            loaders[name] = DataLoader(
                dataset,
                batch_size=self.batch_size * 2,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                drop_last=False,
            )
        return loaders

    def get_dataset_info(self) -> Dict[str, dict]:
        """Return metadata about all loaded datasets."""
        info = {}
        for ds in self._train_datasets:
            info[ds.info.name] = {
                "train_samples": len(ds),
                "val_samples": len(self._val_datasets.get(ds.info.name, [])),
                "num_classes": ds.info.num_classes,
                "task_type": ds.info.task_type,
                "domain": ds.info.domain,
            }
        for name, ds in self._val_datasets.items():
            if name not in info:
                info[name] = {
                    "val_samples": len(ds),
                    "num_classes": ds.info.num_classes,
                    "task_type": ds.info.task_type,
                    "domain": ds.info.domain,
                }
        return info

    def __repr__(self) -> str:
        lines = [f"UnifiedDataPipeline(datasets={len(self._train_datasets)})"]
        for ds in self._train_datasets:
            lines.append(f"  {ds.info.name}: {len(ds)} samples ({ds.info.task_type})")
        return "\n".join(lines)
