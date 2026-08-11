"""
Model checkpointing with distributed training support.

Features:
- Save/load full training state (model, optimizer, scheduler, scaler)
- Distributed-safe (only rank 0 saves)
- Automatic best-model tracking
- Resume from checkpoint
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from medvision.training.distributed import is_main_process, barrier
from medvision.utils.logging import get_logger

logger = get_logger(__name__)


class CheckpointManager:
    """Manages saving/loading training checkpoints.

    Tracks the best model based on a monitored metric and saves
    both periodic and best-model checkpoints.
    """

    def __init__(
        self,
        output_dir: str,
        save_every_n_epochs: int = 5,
        keep_last_n: int = 3,
        monitor_metric: str = "val/auroc_mean",
        monitor_mode: str = "max",
    ):
        self.output_dir = Path(output_dir)
        self.save_every_n_epochs = save_every_n_epochs
        self.keep_last_n = keep_last_n
        self.monitor_metric = monitor_metric
        self.monitor_mode = monitor_mode

        self.best_metric = float("-inf") if monitor_mode == "max" else float("inf")
        self.saved_checkpoints: list[Path] = []

        if is_main_process():
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        metrics: Optional[Dict[str, float]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        """Save a training checkpoint.

        Only the main process (rank 0) saves to avoid conflicts.

        Returns:
            Path to saved checkpoint, or None if not main process
        """
        if not is_main_process():
            barrier()
            return None

        # Build state dict
        state = {
            "epoch": epoch,
            "model": self._get_model_state(model),
            "optimizer": optimizer.state_dict(),
            "best_metric": self.best_metric,
        }

        if scheduler is not None:
            state["scheduler"] = scheduler.state_dict()
        if scaler is not None:
            state["scaler"] = scaler.state_dict()
        if metrics is not None:
            state["metrics"] = metrics
        if extra is not None:
            state.update(extra)

        # Save periodic checkpoint
        if epoch % self.save_every_n_epochs == 0 or epoch == 1:
            path = self.output_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            torch.save(state, path)
            logger.info(f"Saved checkpoint: {path}")
            self.saved_checkpoints.append(path)

            # Clean up old checkpoints
            while len(self.saved_checkpoints) > self.keep_last_n:
                old_path = self.saved_checkpoints.pop(0)
                if old_path.exists():
                    old_path.unlink()
                    logger.debug(f"Removed old checkpoint: {old_path}")

        # Check if this is the best model
        if metrics and self.monitor_metric in metrics:
            current = metrics[self.monitor_metric]
            is_best = (
                (self.monitor_mode == "max" and current > self.best_metric)
                or (self.monitor_mode == "min" and current < self.best_metric)
            )

            if is_best:
                self.best_metric = current
                state["best_metric"] = self.best_metric
                best_path = self.output_dir / "best_model.pt"
                torch.save(state, best_path)
                logger.info(
                    f"New best model! {self.monitor_metric}={current:.4f} "
                    f"(saved to {best_path})"
                )

        # Always save latest
        latest_path = self.output_dir / "latest_checkpoint.pt"
        torch.save(state, latest_path)

        barrier()
        return latest_path

    def load(
        self,
        path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        """Load a checkpoint and restore training state.

        Args:
            path: Path to checkpoint file
            model: Model to load weights into
            optimizer: Optimizer to restore state
            scheduler: Scheduler to restore state
            scaler: GradScaler to restore state
            map_location: Device to map tensors to

        Returns:
            Dict with checkpoint metadata (epoch, metrics, etc.)
        """
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)

        # Load model
        model_state = checkpoint["model"]
        # Handle DDP/FSDP wrapped models
        model_state = {
            k.replace("module.", ""): v for k, v in model_state.items()
        }
        model.load_state_dict(model_state, strict=False)
        logger.info(f"Loaded model from {path}")

        # Restore optimizer
        if optimizer is not None and "optimizer" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
                logger.info("Restored optimizer state")
            except Exception as e:
                logger.warning(f"Could not restore optimizer state: {e}")

        # Restore scheduler
        if scheduler is not None and "scheduler" in checkpoint:
            try:
                scheduler.load_state_dict(checkpoint["scheduler"])
                logger.info("Restored scheduler state")
            except Exception as e:
                logger.warning(f"Could not restore scheduler state: {e}")

        # Restore scaler
        if scaler is not None and "scaler" in checkpoint:
            try:
                scaler.load_state_dict(checkpoint["scaler"])
                logger.info("Restored GradScaler state")
            except Exception as e:
                logger.warning(f"Could not restore scaler state: {e}")

        # Restore best metric
        if "best_metric" in checkpoint:
            self.best_metric = checkpoint["best_metric"]

        return checkpoint

    def _get_model_state(self, model: nn.Module) -> dict:
        """Extract model state dict, handling wrapped models."""
        if hasattr(model, "module"):
            return model.module.state_dict()
        return model.state_dict()
