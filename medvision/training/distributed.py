"""
Distributed training setup for MedVision.

Supports:
- DDP (DistributedDataParallel) — standard multi-GPU
- FSDP (Fully Sharded Data Parallel) — memory-efficient for large models
- Single GPU — automatic fallback

Uses torchrun for launch orchestration.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from medvision.utils.logging import get_logger

logger = get_logger(__name__)


def setup_distributed(backend: str = "nccl") -> dict:
    """Initialize distributed training process group.

    Auto-detects distributed environment from torchrun environment variables.

    Returns:
        Dict with rank, world_size, local_rank, device
    """
    # Check if launched with torchrun
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    elif "SLURM_PROCID" in os.environ:
        # SLURM cluster
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ["SLURM_LOCALID"])
    else:
        # Single GPU
        rank = 0
        world_size = 1
        local_rank = 0

    # Set device
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
        backend = "gloo"  # NCCL doesn't support CPU

    # Initialize process group
    if world_size > 1:
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                rank=rank,
                world_size=world_size,
            )
        logger.info(
            f"Distributed initialized: rank={rank}/{world_size}, "
            f"local_rank={local_rank}, device={device}, backend={backend}"
        )
    else:
        logger.info(f"Single-process training on {device}")

    return {
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "device": device,
        "is_distributed": world_size > 1,
        "is_main": rank == 0,
    }


def wrap_model_ddp(
    model: nn.Module,
    device: torch.device,
    find_unused_parameters: bool = False,
    gradient_as_bucket_view: bool = True,
) -> nn.Module:
    """Wrap model with DistributedDataParallel.

    Args:
        model: The model to wrap
        device: Target device
        find_unused_parameters: Enable for models with conditional branches
        gradient_as_bucket_view: Memory optimization

    Returns:
        DDP-wrapped model
    """
    model = model.to(device)

    if dist.is_initialized():
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            find_unused_parameters=find_unused_parameters,
            gradient_as_bucket_view=gradient_as_bucket_view,
        )
        logger.info("Model wrapped with DDP")

    return model


def wrap_model_fsdp(
    model: nn.Module,
    device: torch.device,
    mixed_precision: bool = True,
    activation_checkpointing: bool = True,
) -> nn.Module:
    """Wrap model with Fully Sharded Data Parallel (FSDP).

    FSDP shards model parameters, gradients, and optimizer states across
    GPUs for significant memory savings. Use for large models (>1B params)
    or when GPU memory is limited.

    Args:
        model: The model to wrap
        device: Target device
        mixed_precision: Enable BF16/FP16 mixed precision
        activation_checkpointing: Trade compute for memory
    """
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import (
        size_based_auto_wrap_policy,
    )

    model = model.to(device)

    # Mixed precision policy
    mp_policy = None
    if mixed_precision:
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        )

    # Auto-wrap policy: wrap modules with >1M parameters
    auto_wrap_policy = size_based_auto_wrap_policy(min_num_params=1_000_000)

    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        auto_wrap_policy=auto_wrap_policy,
        device_id=device,
    )

    # Activation checkpointing
    if activation_checkpointing:
        from torch.distributed.fsdp import (
            apply_activation_checkpointing,
        )

        # Checkpoint transformer blocks to save memory
        check_fn = lambda module: isinstance(module, nn.TransformerEncoderLayer)

        try:
            apply_activation_checkpointing(model, check_fn=check_fn)
            logger.info("Activation checkpointing enabled for transformer blocks")
        except Exception:
            logger.warning("Could not apply activation checkpointing")

    logger.info("Model wrapped with FSDP")
    return model


def cleanup_distributed() -> None:
    """Gracefully teardown distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()
        logger.info("Distributed process group destroyed")


def is_main_process() -> bool:
    """Check if this is the main (rank 0) process."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def barrier() -> None:
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Average a tensor across all processes."""
    if not dist.is_initialized():
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return tensor
