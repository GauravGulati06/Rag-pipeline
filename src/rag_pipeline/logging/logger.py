from __future__ import annotations

import logging
import logging.config
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False


def configure_logging(log_level: str = "INFO", log_dir: str = "logs") -> None:
    """Configure root logging once for console + rotating files."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = log_level.upper()
    resolved_dir = Path(log_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    file_path = resolved_dir / "app.log"

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=file_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.propagate = False

    # Keep third-party noise out of the console by default.
    for noisy_logger in (
        "httpx",
        "urllib3",
        "sentence_transformers",
        "transformers",
        "chromadb.telemetry.product.posthog",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
