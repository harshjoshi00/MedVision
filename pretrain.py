"""
MedVision Self-Supervised Pretraining Entry Point
==================================================

Usage:
    # MAE pretraining
    python pretrain.py pretraining=mae

    # BYOL pretraining
    python pretrain.py pretraining=contrastive

    # Multi-GPU
    torchrun --nproc_per_node=4 pretrain.py pretraining=mae
"""

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from medvision.data.pipeline import UnifiedDataPipeline
from medvision.data.transforms import SSLTransform
from medvision.models.factory import create_model
from medvision.pretraining.contrastive import BYOLPretrainer
from medvision.pretraining.mae import MAEPretrainer
from medvision.training.callbacks import ProgressCallback, TensorBoardCallback
from medvision.training.distributed import cleanup_distributed, setup_distributed
from medvision.training.optimizers import create_optimizer, create_scheduler
from medvision.utils.logging import get_logger, setup_logging


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Self-supervised pretraining entry point."""

    dist_info = setup_distributed()
    setup_logging(level="INFO", rank=dist_info["rank"])
    logger = get_logger(__name__)

    if dist_info["is_main"]:
        logger.info(f"Pretraining config:\n{OmegaConf.to_yaml(cfg)}")

    # Seed
    torch.manual_seed(cfg.get("seed", 42))

    # Create backbone (no classification head)
    backbone = create_model(
        model_name=cfg.model.name,
        num_classes=0,  # Feature extractor only
        in_channels=cfg.model.get("in_channels", 3),
        img_size=cfg.model.get("img_size", 224),
    )

    # Create pretraining wrapper
    pretrain_cfg = cfg.get("pretraining", {})
    method = pretrain_cfg.get("method", "mae")

    if method == "mae":
        pretrainer = MAEPretrainer(
            encoder=backbone,
            mask_ratio=pretrain_cfg.get("mask_ratio", 0.75),
            decoder_dim=pretrain_cfg.get("decoder_dim", 256),
            decoder_depth=pretrain_cfg.get("decoder_depth", 4),
        )
        logger.info("Using MAE pretraining (75% masking)")
    elif method in ("byol", "contrastive"):
        pretrainer = BYOLPretrainer(
            encoder=backbone,
            projection_dim=pretrain_cfg.get("projection_dim", 256),
            momentum=pretrain_cfg.get("momentum", 0.996),
        )
        logger.info("Using BYOL contrastive pretraining")
    else:
        raise ValueError(f"Unknown pretraining method: {method}")

    # Move to device
    device = dist_info["device"]
    pretrainer = pretrainer.to(device)

    if dist_info["is_distributed"]:
        from medvision.training.distributed import wrap_model_ddp
        pretrainer = wrap_model_ddp(pretrainer, device, find_unused_parameters=True)

    # Create data pipeline with SSL transforms
    data_cfg = cfg.data
    pipeline = UnifiedDataPipeline(
        datasets_config=OmegaConf.to_container(data_cfg.datasets, resolve=True),
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.get("num_workers", 4),
        img_size=cfg.model.get("img_size", 224),
        rank=dist_info["rank"],
        world_size=dist_info["world_size"],
    )

    train_loader = pipeline.get_train_loader()

    # Optimizer
    optimizer = create_optimizer(
        model=pretrainer,
        name=cfg.training.get("optimizer", "adamw"),
        lr=cfg.training.get("lr", 1.5e-4),
        weight_decay=cfg.training.get("weight_decay", 0.05),
    )

    scheduler = create_scheduler(
        optimizer=optimizer,
        name="cosine_warmup",
        num_epochs=cfg.training.get("epochs", 100),
        warmup_epochs=cfg.training.get("warmup_epochs", 10),
    )

    # Training loop
    num_epochs = cfg.training.get("epochs", 100)
    output_dir = cfg.get("output_dir", "./outputs/pretrain")
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.training.get("use_amp", True))

    for epoch in range(1, num_epochs + 1):
        pretrainer.train()

        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=cfg.training.get("use_amp", True)):
                if method == "mae":
                    loss, _, _ = pretrainer(images)
                else:
                    # BYOL needs two views — create second view via augmentation
                    # Simple approach: use random flip as second view
                    view2 = torch.flip(images, dims=[-1])
                    loss = pretrainer(images, view2)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(pretrainer.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # BYOL: update target network
            if method in ("byol", "contrastive"):
                if hasattr(pretrainer, "module"):
                    pretrainer.module.update_target()
                else:
                    pretrainer.update_target()

            total_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(num_batches, 1)

        if dist_info["is_main"]:
            logger.info(
                f"Epoch {epoch}/{num_epochs} | "
                f"Loss: {avg_loss:.4f} | "
                f"LR: {scheduler.get_last_lr()[0]:.6f}"
            )

            # Save checkpoint
            if epoch % 10 == 0 or epoch == num_epochs:
                save_path = f"{output_dir}/pretrain_epoch_{epoch:04d}.pt"
                import os
                os.makedirs(output_dir, exist_ok=True)
                model_to_save = pretrainer.module if hasattr(pretrainer, "module") else pretrainer
                torch.save({
                    "epoch": epoch,
                    "model": model_to_save.get_encoder().state_dict(),
                    "pretrainer": model_to_save.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "loss": avg_loss,
                }, save_path)
                logger.info(f"Saved pretrained checkpoint: {save_path}")

    cleanup_distributed()

    if dist_info["is_main"]:
        logger.info("Pretraining complete!")


if __name__ == "__main__":
    main()
