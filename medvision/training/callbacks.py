"""
Training callbacks for extensible training loop behavior.

Callbacks hook into the training loop at specific points without
modifying the core Trainer logic.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from medvision.training.distributed import is_main_process
from medvision.utils.logging import get_logger

logger = get_logger(__name__)


class Callback:
    """Base callback class — override methods to add behavior."""

    def on_train_start(self, trainer: Any) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        pass

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: Dict[str, float]) -> None:
        pass

    def on_batch_start(self, trainer: Any, batch_idx: int) -> None:
        pass

    def on_batch_end(
        self, trainer: Any, batch_idx: int, loss: float, metrics: Dict[str, float]
    ) -> None:
        pass

    def on_validation_end(self, trainer: Any, metrics: Dict[str, float]) -> None:
        pass


class TensorBoardCallback(Callback):
    """Log metrics and learning rates to TensorBoard."""

    def __init__(self, log_dir: str):
        if is_main_process():
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
        else:
            self.writer = None
        self._global_step = 0

    def on_batch_end(self, trainer, batch_idx, loss, metrics):
        if self.writer is None:
            return
        self._global_step += 1
        self.writer.add_scalar("train/loss", loss, self._global_step)
        for key, value in metrics.items():
            self.writer.add_scalar(f"train/{key}", value, self._global_step)

        # Log learning rate
        if hasattr(trainer, "optimizer"):
            lr = trainer.optimizer.param_groups[0]["lr"]
            self.writer.add_scalar("train/lr", lr, self._global_step)

    def on_epoch_end(self, trainer, epoch, metrics):
        if self.writer is None:
            return
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, epoch)

    def on_validation_end(self, trainer, metrics):
        if self.writer is None:
            return
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, self._global_step)

    def on_train_end(self, trainer):
        if self.writer:
            self.writer.close()


class ProgressCallback(Callback):
    """Rich progress bar and logging."""

    def __init__(self):
        self._epoch_start_time = 0

    def on_epoch_start(self, trainer, epoch):
        if is_main_process():
            self._epoch_start_time = time.time()
            logger.info(f"{'='*60}")
            logger.info(f"Epoch {epoch}/{trainer.num_epochs}")
            logger.info(f"{'='*60}")

    def on_epoch_end(self, trainer, epoch, metrics):
        if is_main_process():
            elapsed = time.time() - self._epoch_start_time
            metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
            logger.info(f"Epoch {epoch} completed in {elapsed:.1f}s | {metrics_str}")


class EarlyStoppingCallback(Callback):
    """Stop training when a metric stops improving."""

    def __init__(
        self,
        monitor: str = "val/loss",
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 1e-4,
    ):
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = float("inf") if mode == "min" else float("-inf")
        self.counter = 0

    def on_epoch_end(self, trainer, epoch, metrics):
        if self.monitor not in metrics:
            return

        current = metrics[self.monitor]
        improved = (
            (self.mode == "min" and current < self.best - self.min_delta)
            or (self.mode == "max" and current > self.best + self.min_delta)
        )

        if improved:
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if is_main_process():
                logger.info(
                    f"EarlyStopping: {self.counter}/{self.patience} "
                    f"(best {self.monitor}={self.best:.4f})"
                )

            if self.counter >= self.patience:
                if is_main_process():
                    logger.info(f"Early stopping triggered after {epoch} epochs")
                trainer.should_stop = True


class GradientMonitorCallback(Callback):
    """Monitor gradient norms for debugging training stability."""

    def __init__(self, log_every: int = 100):
        self.log_every = log_every
        self._step = 0

    def on_batch_end(self, trainer, batch_idx, loss, metrics):
        self._step += 1
        if self._step % self.log_every != 0 or not is_main_process():
            return

        model = trainer.model
        if hasattr(model, "module"):
            model = model.module

        total_norm = 0.0
        for param in model.parameters():
            if param.grad is not None:
                total_norm += param.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5

        logger.info(f"Step {self._step} | Grad norm: {total_norm:.4f} | Loss: {loss:.4f}")
