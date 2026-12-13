"""Logging setup.

Console logs stay human readable. Each request writes one line with method,
path, status code and duration, which is enough to debug a lab install.
"""

from __future__ import annotations

import logging
import sys


def configure(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("jrt")
    if logger.handlers:
        logger.setLevel(level)
        return logger
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


log = configure()
