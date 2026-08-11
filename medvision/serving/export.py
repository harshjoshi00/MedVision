"""
Model export utilities for production deployment.

Exports MedViT models to ONNX and TorchScript formats for
inference without Python/PyTorch dependency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn

from medvision.utils.logging import get_logger

logger = get_logger(__name__)


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_size: Tuple[int, int] = (224, 224),
    in_channels: int = 3,
    batch_size: int = 1,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> str:
    """Export model to ONNX format.

    Args:
        model: PyTorch model (must be in eval mode)
        output_path: Where to save the .onnx file
        input_size: (H, W) input resolution
        in_channels: Number of input channels
        batch_size: Static batch size (ignored if dynamic_batch=True)
        opset_version: ONNX opset version
        dynamic_batch: Allow variable batch size

    Returns:
        Path to the exported ONNX model
    """
    model.eval()
    device = next(model.parameters()).device

    # Create dummy input
    dummy_input = torch.randn(
        batch_size, in_channels, *input_size,
        device=device,
    )

    output_path = str(Path(output_path).with_suffix(".onnx"))

    # Dynamic axes for variable batch size
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        }

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
    )

    logger.info(f"ONNX model exported to {output_path}")

    # Validate
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model validation passed ✓")
    except ImportError:
        logger.warning("onnx package not available for validation")
    except Exception as e:
        logger.error(f"ONNX validation failed: {e}")

    return output_path


def export_to_torchscript(
    model: nn.Module,
    output_path: str,
    input_size: Tuple[int, int] = (224, 224),
    in_channels: int = 3,
    method: str = "trace",
) -> str:
    """Export model to TorchScript format.

    Args:
        model: PyTorch model
        output_path: Where to save the .pt file
        input_size: (H, W) input resolution
        in_channels: Number of input channels
        method: 'trace' or 'script'

    Returns:
        Path to exported TorchScript model
    """
    model.eval()
    device = next(model.parameters()).device

    output_path = str(Path(output_path).with_suffix(".torchscript.pt"))

    if method == "trace":
        dummy_input = torch.randn(1, in_channels, *input_size, device=device)
        scripted = torch.jit.trace(model, dummy_input)
    elif method == "script":
        scripted = torch.jit.script(model)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'trace' or 'script'.")

    scripted.save(output_path)
    logger.info(f"TorchScript model exported to {output_path}")

    return output_path
