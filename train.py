"""
MedVision Training Entry Point
===============================

Usage:
    # Single GPU training
    python train.py

    # Override config
    python train.py model=medvit_small training.batch_size=64

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 train.py training=distributed

    # Resume training
    python train.py resume_from=./outputs/latest_checkpoint.pt
"""

import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from medvision.data.pipeline import UnifiedDataPipeline
from medvision.evaluation.metrics import compute_medical_metrics
from medvision.models.factory import create_model
from medvision.models.heads import MultiTaskHead
from medvision.training.callbacks import (
    EarlyStoppingCallback,
    GradientMonitorCallback,
    ProgressCallback,
    TensorBoardCallback,
)
from medvision.training.checkpointing import CheckpointManager
from medvision.training.distributed import cleanup_distributed, setup_distributed
from medvision.training.losses import AsymmetricBCELoss, FocalLoss
from medvision.training.optimizers import create_optimizer, create_scheduler
from medvision.training.trainer import Trainer
from medvision.utils.logging import get_logger, setup_logging


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training entry point with Hydra config management."""

    # Setup distributed training
    dist_info = setup_distributed()
    setup_logging(
        level=cfg.get("log_level", "INFO"),
        rank=dist_info["rank"],
    )
    logger = get_logger(__name__)

    # Log config
    if dist_info["is_main"]:
        logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    # Set seed for reproducibility
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Determine target image resolution
    model_cfg = cfg.model
    img_size = cfg.training.get("img_size", model_cfg.get("img_size", 224))
    use_clahe = cfg.training.get("use_clahe", False)

    # Create data pipeline
    data_cfg = cfg.data
    from medvision.data.transforms import MedicalEvalTransform, MedicalTrainTransform
    train_transform = MedicalTrainTransform(img_size=img_size, use_clahe=use_clahe)
    eval_transform = MedicalEvalTransform(img_size=img_size)

    pipeline = UnifiedDataPipeline(
        datasets_config=OmegaConf.to_container(data_cfg.datasets, resolve=True),
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.get("num_workers", 4),
        img_size=img_size,
        rank=dist_info["rank"],
        world_size=dist_info["world_size"],
        train_transform=train_transform,
        eval_transform=eval_transform,
    )

    # Detect dataset num_classes automatically if not overridden in cfg
    ds_info = pipeline.get_dataset_info()
    detected_num_classes = None
    if ds_info:
        first_ds = list(ds_info.values())[0]
        detected_num_classes = first_ds.get("num_classes")

    num_classes = cfg.get("num_classes", detected_num_classes or model_cfg.get("num_classes", 14))

    # Create model
    model = create_model(
        model_name=model_cfg.name,
        num_classes=num_classes,
        in_channels=model_cfg.get("in_channels", 3),
        img_size=img_size,
    )

    if dist_info["is_main"]:
        params = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(f"Model: {model_cfg.name} (img_size={img_size}, num_classes={num_classes}) | Parameters: {params:.1f}M")

    # Move to device and wrap for distributed
    device = dist_info["device"]
    model = model.to(device)

    if dist_info["is_distributed"]:
        from medvision.training.distributed import wrap_model_ddp
        model = wrap_model_ddp(model, device)

    train_loader = pipeline.get_train_loader()
    val_loaders = pipeline.get_val_loaders()

    # Create loss function
    loss_name = cfg.training.get("loss", "focal")
    if loss_name == "asymmetric_bce":
        loss_fn = AsymmetricBCELoss()
    elif loss_name == "focal":
        loss_fn = FocalLoss(gamma=cfg.training.get("focal_gamma", 2.0))
    else:
        loss_fn = torch.nn.CrossEntropyLoss()

    # Create optimizer
    optimizer = create_optimizer(
        model=model,
        name=cfg.training.get("optimizer", "adamw"),
        lr=cfg.training.lr,
        weight_decay=cfg.training.get("weight_decay", 0.05),
        layer_decay=cfg.training.get("layer_decay", None),
    )

    # Create scheduler
    scheduler = create_scheduler(
        optimizer=optimizer,
        name=cfg.training.get("scheduler", "cosine_warmup"),
        num_epochs=cfg.training.epochs,
        warmup_epochs=cfg.training.get("warmup_epochs", 5),
        min_lr=cfg.training.get("min_lr", 1e-6),
    )

    # Create callbacks
    output_dir = cfg.get("output_dir", "./outputs")
    callbacks = [
        ProgressCallback(),
        TensorBoardCallback(log_dir=f"{output_dir}/tensorboard"),
        GradientMonitorCallback(log_every=200),
    ]

    if cfg.training.get("early_stopping", False):
        callbacks.append(EarlyStoppingCallback(
            patience=cfg.training.get("patience", 10),
        ))

    # Validation metric function
    def val_metric_fn(preds, labels, ds_name):
        ds_info = pipeline.get_dataset_info().get(ds_name, {})
        task_type = ds_info.get("task_type", "multiclass")
        return compute_medical_metrics(preds, labels, task_type=task_type)

    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loaders=val_loaders,
        scheduler=scheduler,
        num_epochs=cfg.training.epochs,
        output_dir=output_dir,
        device=device,
        use_amp=cfg.training.get("use_amp", True),
        grad_accumulation_steps=cfg.training.get("grad_accumulation_steps", 1),
        grad_clip_norm=cfg.training.get("grad_clip_norm", 1.0),
        val_every_n_epochs=cfg.training.get("val_every_n_epochs", 1),
        val_metric_fn=val_metric_fn,
        callbacks=callbacks,
        resume_from=cfg.get("resume_from", None),
    )

    # Train!
    if dist_info["is_main"]:
        logger.info("Starting training...")

    final_metrics = trainer.fit()

    if dist_info["is_main"]:
        logger.info(f"Training complete! Final metrics: {final_metrics}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
