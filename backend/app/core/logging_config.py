import logging
import sys
from typing import Any, Dict


class StructuredFormatter(logging.Formatter):
    """
    Standard structured log formatter for Forensic Vision.
    Ensures safe, structured, and consistent output without dumping binary/media data.
    """
    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        level = record.levelname
        msg = record.getMessage()
        extra_info = ""
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            # Format sanitized metadata
            sanitized = {k: v for k, v in record.extra_data.items() if not k.startswith("_")}
            extra_info = f" | {sanitized}"
        return f"[{timestamp}] [{level:<8}] [{record.name}] {msg}{extra_info}"


def setup_logging(debug: bool = False) -> logging.Logger:
    level = logging.DEBUG if debug else logging.INFO
    
    root_logger = logging.getLogger("forensic_vision")
    root_logger.setLevel(level)

    # Avoid duplicate handlers
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(handler)

    return root_logger


logger = setup_logging()
