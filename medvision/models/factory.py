"""
Model factory and registry for MedViT.

Provides a clean interface for creating models by name, with optional
Hydra integration for config-driven instantiation.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import torch.nn as nn

from medvision.models.medvit import (
    MEDVIT_CONFIGS,
    MedViT,
    MedViTConfig,
    medvit_base,
    medvit_large,
    medvit_small,
)

# ---------------------------------------------------------------------------
# Global model registry
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {}


def register_model(name: str):
    """Decorator to register a model constructor in the global registry.

    Usage:
        @register_model("my_custom_model")
        def my_custom_model(num_classes=1000, **kwargs):
            return MyModel(num_classes=num_classes, **kwargs)
    """

    def decorator(fn: Callable[..., nn.Module]):
        if name in _MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' already registered")
        _MODEL_REGISTRY[name] = fn
        return fn

    return decorator


def create_model(
    model_name: str,
    num_classes: int = 1000,
    pretrained: bool = False,
    checkpoint_path: Optional[str] = None,
    **kwargs: Any,
) -> nn.Module:
    """Create a model by name from the registry.

    Args:
        model_name: Name of the registered model
        num_classes: Number of output classes
        pretrained: Load pretrained weights (if available)
        checkpoint_path: Path to a custom checkpoint file
        **kwargs: Additional model-specific arguments

    Returns:
        Instantiated model

    Example:
        model = create_model("medvit_base", num_classes=14)
        model = create_model("medvit_small", num_classes=4, in_channels=1)
    """
    if model_name not in _MODEL_REGISTRY:
        available = list(_MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available}"
        )

    # Create model
    model = _MODEL_REGISTRY[model_name](num_classes=num_classes, **kwargs)

    # Load checkpoint if specified
    if checkpoint_path is not None:
        import torch

        try:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        # Handle wrapped state dicts (e.g., from DDP/FSDP)
        if "model" in state_dict:
            state_dict = state_dict["model"]
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        # Strip 'module.' prefix from DDP
        state_dict = {
            k.replace("module.", ""): v for k, v in state_dict.items()
        }
        model_state = model.state_dict()
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape != v.shape:
                continue
            filtered_state_dict[k] = v

        model.load_state_dict(filtered_state_dict, strict=False)

    return model


def list_models() -> list[str]:
    """List all registered model names."""
    return sorted(_MODEL_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Register built-in MedViT variants
# ---------------------------------------------------------------------------

@register_model("medvit_small")
def _medvit_small(num_classes: int = 1000, **kwargs) -> MedViT:
    return medvit_small(num_classes=num_classes, **kwargs)


@register_model("medvit_base")
def _medvit_base(num_classes: int = 1000, **kwargs) -> MedViT:
    return medvit_base(num_classes=num_classes, **kwargs)


@register_model("medvit_large")
def _medvit_large(num_classes: int = 1000, **kwargs) -> MedViT:
    return medvit_large(num_classes=num_classes, **kwargs)


# ---------------------------------------------------------------------------
# Feature extractor helper
# ---------------------------------------------------------------------------

def create_feature_extractor(
    model_name: str = "medvit_base",
    checkpoint_path: Optional[str] = None,
    **kwargs: Any,
) -> MedViT:
    """Create a MedViT model configured as a pure feature extractor (no head).

    Args:
        model_name: Which MedViT variant to use
        checkpoint_path: Optional pretrained checkpoint

    Returns:
        MedViT with num_classes=0 (Identity head)
    """
    return create_model(
        model_name,
        num_classes=0,
        checkpoint_path=checkpoint_path,
        **kwargs,
    )
