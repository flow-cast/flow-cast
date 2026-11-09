"""Logging setup driven by configs/logging_config.yaml."""
import logging
import logging.config

from flow_cast.common.paths import load_config

_configured = False


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        logging.config.dictConfig(load_config("logging_config"))
        _configured = True
    return logging.getLogger(name)
