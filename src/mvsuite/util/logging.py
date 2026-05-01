from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure(level: str | int = "INFO", log_file: Path | None = None) -> None:
    """Configure root logging once. Idempotent."""
    root = logging.getLogger()
    if getattr(configure, "_done", False):
        root.setLevel(level)
        return

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        rot = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        rot.setFormatter(fmt)
        root.addHandler(rot)

    root.setLevel(level)
    # Quiet down chatty third-party libs we don't care about at INFO.
    for noisy in ("matplotlib", "numba", "PIL", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    configure._done = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def env_log_level(default: str = "INFO") -> str:
    return os.environ.get("MVSUITE_LOG", default).upper()
