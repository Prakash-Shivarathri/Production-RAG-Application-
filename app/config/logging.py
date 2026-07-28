"""Centralized logging configuration.

Configures the root logger once at application startup with a consistent,
timestamped format so log lines are uniform across every module. Modules
should call `logging.getLogger(__name__)` rather than configuring their own
handlers.
"""

import logging
import sys

from app.config.settings import settings


def configure_logging() -> None:
    """Set up root logging handlers and formatting. Call once at startup."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(settings.log_level.upper())
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Quiet down noisy third-party loggers unless we're debugging.
    if settings.log_level.upper() != "DEBUG":
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
