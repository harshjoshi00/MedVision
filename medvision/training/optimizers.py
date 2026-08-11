"""
Optimizer and learning rate scheduler factories.

Provides config-driven creation of optimizers and schedulers
with sensible defaults for medical imaging.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    OneCycleLR,
    SequentialLR,
    StepLR,
)


def create_optimizer(
    model: nn.Module,
    name: str = "adamw",
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    betas: tuple = (0.9, 0.999),
    momentum: float = 0.9,
    layer_decay: Optional[float] = None,
    **kwargs,
) -> torch.optim.Optimizer:
    """Create an optimizer with optional layer-wise learning rate decay.

    Layer decay applies smaller learning rates to earlier layers,
    which is beneficial when fine-tuning pretrained models.

    Args:
        model: The model to optimize
        name: Optimizer name ('adamw', 'adam', 'sgd')
        lr: Base learning rate
        weight_decay: Weight decay (L2 regularization)
        betas: Adam betas
        momentum: SGD momentum
        layer_decay: If set, apply layer-wise LR decay (e.g., 0.75)
    """
    # Separate parameters into weight decay and no weight decay groups
    if layer_decay is not None and hasattr(model, "stage1"):
        param_groups = _build_layer_decay_params(model, lr, weight_decay, layer_decay)
    else:
        decay_params = []
        no_decay_params = []
        for name_p, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or "bias" in name_p or "norm" in name_p:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    # Create optimizer
    name = name.lower()
    if name == "adamw":
        return AdamW(param_groups, lr=lr, betas=betas, **kwargs)
    elif name == "adam":
        return Adam(param_groups, lr=lr, betas=betas, **kwargs)
    elif name == "sgd":
        return SGD(param_groups, lr=lr, momentum=momentum, **kwargs)
    else:
        raise ValueError(f"Unknown optimizer: {name}. Use 'adamw', 'adam', or 'sgd'.")


def _build_layer_decay_params(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    layer_decay: float,
) -> list:
    """Build parameter groups with layer-wise learning rate decay.

    Later stages (deeper) get higher learning rates.
    Earlier stages (shallower) get lower learning rates.
    """
    # Assign layers to groups based on stage
    layer_groups = {}
    num_layers = 4  # MedViT has 4 stages

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Determine which stage this parameter belongs to
        if "stem" in name:
            layer_id = 0
        elif "stage1" in name:
            layer_id = 1
        elif "stage2" in name or "downsample1" in name:
            layer_id = 2
        elif "stage3" in name or "downsample2" in name:
            layer_id = 3
        elif "stage4" in name or "downsample3" in name:
            layer_id = 4
        else:
            layer_id = num_layers + 1  # Head

        if layer_id not in layer_groups:
            layer_groups[layer_id] = {"decay": [], "no_decay": []}

        if param.ndim <= 1 or "bias" in name or "norm" in name:
            layer_groups[layer_id]["no_decay"].append(param)
        else:
            layer_groups[layer_id]["decay"].append(param)

    param_groups = []
    max_layer = max(layer_groups.keys())

    for layer_id, params in sorted(layer_groups.items()):
        scale = layer_decay ** (max_layer - layer_id)
        layer_lr = lr * scale

        if params["decay"]:
            param_groups.append({
                "params": params["decay"],
                "lr": layer_lr,
                "weight_decay": weight_decay,
            })
        if params["no_decay"]:
            param_groups.append({
                "params": params["no_decay"],
                "lr": layer_lr,
                "weight_decay": 0.0,
            })

    return param_groups


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str = "cosine_warmup",
    num_epochs: int = 100,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6,
    steps_per_epoch: Optional[int] = None,
    **kwargs,
) -> torch.optim.lr_scheduler._LRScheduler:
    """Create a learning rate scheduler.

    Args:
        optimizer: The optimizer
        name: Scheduler name
        num_epochs: Total training epochs
        warmup_epochs: Linear warmup epochs
        min_lr: Minimum learning rate
        steps_per_epoch: Steps per epoch (required for OneCycleLR)
    """
    name = name.lower()

    if name == "cosine_warmup":
        # Linear warmup + cosine annealing
        warmup = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        T_max = max(1, num_epochs - warmup_epochs)
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=T_max,
            eta_min=min_lr,
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    elif name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=min_lr)

    elif name == "step":
        step_size = kwargs.get("step_size", 30)
        gamma = kwargs.get("gamma", 0.1)
        return StepLR(optimizer, step_size=step_size, gamma=gamma)

    elif name == "onecycle":
        if steps_per_epoch is None:
            raise ValueError("steps_per_epoch required for OneCycleLR")
        max_lr = optimizer.param_groups[0]["lr"]
        return OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
        )

    elif name == "cosine_restarts":
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=kwargs.get("T_0", 10),
            T_mult=kwargs.get("T_mult", 2),
            eta_min=min_lr,
        )

    else:
        raise ValueError(f"Unknown scheduler: {name}")
