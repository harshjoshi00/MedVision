"""
Structured logging for MedVision.

Uses rich for beautiful console output and standard logging
for file-based audit trails.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler


_CONSOLE = Console()
_CONFIGURED = False


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    rank: int = 0,
) -> None:
    """Configure logging for the entire application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to write logs to file
        rank: Distributed rank — only rank 0 logs to console
    """
    global _CONFIGURED

    log_level = getattr(logging, level.upper(), logging.INFO)

    handlers = []

    # Console handler (only rank 0 in distributed mode)
    if rank == 0:
        rich_handler = RichHandler(
            console=_CONSOLE,
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        rich_handler.setLevel(log_level)
        handlers.append(rich_handler)

    # File handler (all ranks, for debugging distributed issues)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(
            str(log_path / f"rank_{rank}.log") if rank > 0 else str(log_path),
            mode="a",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        handlers.append(file_handler)

    # Configure root logger
    logging.basicConfig(
        level=log_level,
        handlers=handlers,
        force=True,
    )

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Get a named logger.

    If logging hasn't been configured yet, sets up a default configuration.
    """
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(name)
