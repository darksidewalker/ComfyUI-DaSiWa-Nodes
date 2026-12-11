"""Logging for the in-process ACE Music Flash nodes.

The reference program uses loguru across its service and workers; inside the
node pack the same calls go to the standard library so the pack keeps its
dependency set. ``configure`` names the component once per process; ``get_logger``
returns a logger whose name carries the component.
"""

import logging
import os
import sys
from pathlib import Path

_ROOT = "ace_flash"
_CONFIGURED = False


def configure(component: str, *, level: str | None = None, logfile=None, quiet: bool = False):
    """Send this process's ACE Music log lines to stderr and, when given, to a file."""
    global _CONFIGURED
    level = level or os.environ.get("ACEMUSIC_LOG_LEVEL", "INFO")
    root = logging.getLogger(_ROOT)
    if not _CONFIGURED:
        root.handlers.clear()
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        root.addHandler(handler)
        _CONFIGURED = True
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    if logfile is not None:
        destination = Path(logfile)
        destination.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(destination, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        root.addHandler(file_handler)
    return logging.getLogger(f"{_ROOT}.{component}")


def get_logger(component: str):
    """A logger whose lines are named after the part of the program that wrote them."""
    return logging.getLogger(f"{_ROOT}.{component}")
