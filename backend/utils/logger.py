# backend/utils/logger.py
# ─────────────────────────────────────────────────────────────────────────────
# Logger Module
# Configures structured logging using Python's built-in logging.
# Every module gets its own named logger via get_logger().
# ─────────────────────────────────────────────────────────────────────────────

import logging
import sys
from config.settings import settings


def setup_logging() -> None:
    """
    Configures the root logger once at application startup.
    After calling this, any `logging.getLogger(name)` call anywhere
    in the codebase will inherit this format and level.
    """
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Format: timestamp | level | logger name | message
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=log_level,
        format=log_format,
        datefmt=date_format,
        handlers=[
            # StreamHandler → prints to terminal
            logging.StreamHandler(sys.stdout),
        ],
    )

    # Quieten noisy third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Returns a named logger for a specific module.

    Usage in any file:
        from utils.logger import get_logger
        logger = get_logger(__name__)
        logger.info("Server started")

    __name__ is Python's built-in that gives the module's
    dotted path, e.g. "api.routes.research"
    """
    return logging.getLogger(name)