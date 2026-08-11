"""
Generic component registry pattern.

Used across MedVision for datasets, models, losses, optimizers, etc.
Enables config-driven component instantiation.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type


class Registry:
    """A named registry of components.

    Example:
        DATASETS = Registry("datasets")

        @DATASETS.register("chestxray14")
        class ChestXray14Dataset:
            ...

        dataset_cls = DATASETS.get("chestxray14")
        dataset = DATASETS.build("chestxray14", root="/data", split="train")
    """

    def __init__(self, name: str):
        self.name = name
        self._registry: Dict[str, Any] = {}

    def register(self, name: str):
        """Decorator to register a class or function."""

        def decorator(cls_or_fn):
            if name in self._registry:
                raise ValueError(
                    f"'{name}' is already registered in {self.name} registry"
                )
            self._registry[name] = cls_or_fn
            return cls_or_fn

        return decorator

    def get(self, name: str) -> Any:
        """Get a registered component by name."""
        if name not in self._registry:
            available = list(self._registry.keys())
            raise KeyError(
                f"'{name}' not found in {self.name} registry. "
                f"Available: {available}"
            )
        return self._registry[name]

    def build(self, name: str, *args, **kwargs) -> Any:
        """Instantiate a registered component."""
        cls_or_fn = self.get(name)
        return cls_or_fn(*args, **kwargs)

    def list(self) -> list[str]:
        """List all registered names."""
        return sorted(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __repr__(self) -> str:
        return f"Registry(name={self.name}, entries={self.list()})"
