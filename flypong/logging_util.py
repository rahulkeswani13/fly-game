"""Logging helpers for flypong.

``get_logger(name)`` returns a standard-library logger writing to **stderr**
with a concise format. The level comes from the ``FLYPONG_LOG`` environment
variable (e.g. ``DEBUG``, ``INFO``, ``WARNING``); the default is ``INFO`` and
invalid values fall back to ``INFO``.

Usage:
    from flypong.logging_util import get_logger

    log = get_logger(__name__)
    log.info("loaded %s", thing)
"""

from __future__ import annotations

import logging
import os
import sys

__all__ = ["get_logger"]

ENV_LEVEL_VAR = "FLYPONG_LOG"
DEFAULT_LEVEL = "INFO"

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"


def _resolve_level() -> int:
    """Map the FLYPONG_LOG env var to a logging level, defaulting to INFO."""
    name = os.environ.get(ENV_LEVEL_VAR, DEFAULT_LEVEL).strip().upper()
    level = getattr(logging, name, None)
    if not isinstance(level, int):
        return logging.INFO
    return level


def get_logger(name: str) -> logging.Logger:
    """Return a logger writing a concise format to stderr.

    The handler is installed once per logger name; the level is re-read from
    ``FLYPONG_LOG`` on every call so tests can adjust it via monkeypatch.
    """
    logger = logging.getLogger(name)
    if not any(
        isinstance(h, logging.StreamHandler) and getattr(h, "_flypong_stderr", False)
        for h in logger.handlers
    ):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        handler._flypong_stderr = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(_resolve_level())
    return logger
