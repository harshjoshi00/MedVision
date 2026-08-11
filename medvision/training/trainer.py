"""
Main training loop for MedVision.

Handles:
- Supervised training (single or multi-task)
- Automatic mixed precision (AMP) with gradient scaling
- Gradient accumulation for effective large batches
- Gradient clipping for training stability
- Validation at configurable intervals
- Callback system for extensibility
- Distributed training integration
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from medvision.training.callbacks import Callback, ProgressCallback
from medvision.training.checkpointing import CheckpointManager
from medvision.training.distributed import all_reduce_mean, is_main_process
from medvision.utils.logging import get_logger

logger = get_logger(__name__)


class Trainer:
    """Main training loop for MedVision models.

    Supports both single-task and multi-task training across
    multiple medical image datasets with distributed training.

    Example:
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            train_loader=train_loader,
            val_loaders={"chestxray14": val_loader},
            num_epochs=100,
            output_dir="./outputs/run_001",
        )
        trainer.fit()
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        train_loader: DataLoader,
        val_loaders: Optional[Dict[str, DataLoader]] = None,
        scheduler: Optional[Any] = None,
        num_epochs: int = 100,
        output_dir: str = "./outputs",
        device: torch.device = torch.device("cuda"),
        # AMP
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        # Gradient
        grad_accumulation_steps: int = 1,
        grad_clip_norm: float = 1.0,
        # Validation
        val_every_n_epochs: int = 1,
        val_metric_fn: Optional[Callable] = None,
        # Callbacks
        callbacks: Optional[List[Callback]] = None,
        # Resume
        resume_from: Optional[str] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loaders = val_loaders or {}
        self.num_epochs = num_epochs
        self.output_dir = Path(output_dir)
        self.device = device
        self.use_amp = use_amp and torch.cuda.is_available()
        self.amp_dtype = amp_dtype
        self.grad_accumulation_steps = grad_accumulation_steps
        self.grad_clip_norm = grad_clip_norm
        self.val_every_n_epochs = val_every_n_epochs
        self.val_metric_fn = val_metric_fn

        # State
        self.current_epoch = 0
        self.global_step = 0
        self.should_stop = False

        # AMP scaler
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Checkpoint manager
        self.checkpoint_mgr = CheckpointManager(
            output_dir=str(self.output_dir / "checkpoints"),
        )

        # Callbacks
        self.callbacks = callbacks or [ProgressCallback()]

        # Resume from checkpoint
        if resume_from is not None:
            self._resume(resume_from)

    def fit(self) -> Dict[str, float]:
        """Run the full training loop.

        Returns:
            Dict of final metrics
        """
        self._call_callbacks("on_train_start")
        final_metrics = {}

        try:
            for epoch in range(self.current_epoch + 1, self.num_epochs + 1):
                if self.should_stop:
                    logger.info("Training stopped early")
                    break

                self.current_epoch = epoch

                # Update sampler epoch for distributed training
                if hasattr(self.train_loader.sampler, "set_epoch"):
                    self.train_loader.sampler.set_epoch(epoch)

                # Train one epoch
                self._call_callbacks("on_epoch_start", epoch=epoch)
                train_metrics = self._train_epoch(epoch)

                # Validation
                val_metrics = {}
                if epoch % self.val_every_n_epochs == 0 and self.val_loaders:
                    val_metrics = self._validate(epoch)
                    self._call_callbacks("on_validation_end", metrics=val_metrics)

                # Combine metrics
                all_metrics = {**train_metrics, **val_metrics}
                self._call_callbacks("on_epoch_end", epoch=epoch, metrics=all_metrics)

                # Step scheduler
                if self.scheduler is not None:
                    self.scheduler.step()

                # Save checkpoint
                self.checkpoint_mgr.save(
                    epoch=epoch,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    metrics=all_metrics,
                )

                final_metrics = all_metrics

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            # Save emergency checkpoint
            self.checkpoint_mgr.save(
                epoch=self.current_epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
            )

        self._call_callbacks("on_train_end")
        return final_metrics

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch.

        Returns:
            Dict of training metrics (loss, etc.)
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            self._call_callbacks("on_batch_start", batch_idx=batch_idx)

            # Move data to device
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].to(self.device, non_blocking=True)

            # Forward pass with AMP
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                loss = loss / self.grad_accumulation_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient accumulation step
            if (batch_idx + 1) % self.grad_accumulation_steps == 0:
                # Unscale before clipping
                self.scaler.unscale_(self.optimizer)

                # Gradient clipping
                if self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip_norm
                    )

                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            actual_loss = loss.item() * self.grad_accumulation_steps
            total_loss += actual_loss
            num_batches += 1
            self.global_step += 1

            batch_metrics = {"loss": actual_loss}
            self._call_callbacks(
                "on_batch_end",
                batch_idx=batch_idx,
                loss=actual_loss,
                metrics=batch_metrics,
            )

        avg_loss = total_loss / max(num_batches, 1)

        # Synchronize loss across distributed processes
        avg_loss_tensor = torch.tensor(avg_loss, device=self.device)
        avg_loss_tensor = all_reduce_mean(avg_loss_tensor)

        return {"train/loss": avg_loss_tensor.item()}

    @torch.no_grad()
    def _validate(self, epoch: int) -> Dict[str, float]:
        """Run validation across all validation datasets.

        Returns:
            Dict of validation metrics per dataset
        """
        self.model.eval()
        all_metrics = {}

        for ds_name, val_loader in self.val_loaders.items():
            total_loss = 0.0
            all_preds = []
            all_labels = []
            num_batches = 0

            for batch in val_loader:
                images = batch["image"].to(self.device, non_blocking=True)
                labels = batch["label"].to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                    outputs = self.model(images)
                    loss = self.loss_fn(outputs, labels)

                total_loss += loss.item()
                all_preds.append(outputs.cpu())
                all_labels.append(labels.cpu())
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            all_metrics[f"val/{ds_name}/loss"] = avg_loss

            # Compute custom metrics if provided
            if self.val_metric_fn is not None:
                preds = torch.cat(all_preds, dim=0)
                labels = torch.cat(all_labels, dim=0)
                custom_metrics = self.val_metric_fn(preds, labels, ds_name)
                for k, v in custom_metrics.items():
                    all_metrics[f"val/{ds_name}/{k}"] = v

        # Compute mean validation loss
        val_losses = [v for k, v in all_metrics.items() if k.endswith("/loss")]
        if val_losses:
            all_metrics["val/loss"] = sum(val_losses) / len(val_losses)

        if is_main_process():
            metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in all_metrics.items())
            logger.info(f"Validation: {metrics_str}")

        return all_metrics

    def _resume(self, checkpoint_path: str) -> None:
        """Resume training from a checkpoint."""
        checkpoint = self.checkpoint_mgr.load(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
        )
        self.current_epoch = checkpoint.get("epoch", 0)
        logger.info(f"Resumed from epoch {self.current_epoch}")

    def _call_callbacks(self, method: str, **kwargs) -> None:
        """Call a method on all registered callbacks."""
        for cb in self.callbacks:
            fn = getattr(cb, method, None)
            if fn is not None:
                fn(self, **kwargs)
