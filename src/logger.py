"""
logger.py  [Shared logging setup]
=================================
Purpose   Configure logging ONCE per process, so every module writes the same timestamped format
Input     A level name from config.yaml (logging.level) and, optionally, a log file
Output    Log lines on the console and, when a file is given, in that file too
Called by main.py (console + logs/pipeline.log) and api.py (console only: Render collects stdout)

Why it matters
- Each module only does ``logger = logging.getLogger(__name__)``; the entry point decides
  where the lines go
- The file is the audit trail of a run: CI uploads it as evidence and prints the gate result from it
- A wrong level name fails loudly instead of silently logging at another level

Tests     tests/test_logger.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Send every module's log lines to the console and, optionally, to a file.

    Args:
        level: One of DEBUG, INFO, WARNING, ERROR, CRITICAL (any letter case).
        log_file: File that also receives the lines (its folder is created). None = console only.

    Raises:
        ValueError: If ``level`` is not a known level name.

    Why: a second call replaces the earlier setup (``force=True``), so lines are never doubled.
    """
    name = str(level).strip().upper()
    if name not in LEVELS:
        raise ValueError(f"config.yaml: logging.level must be one of {list(LEVELS)}, got {level!r}")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=name, format=LOG_FORMAT, datefmt=DATE_FORMAT, handlers=handlers, force=True
    )
