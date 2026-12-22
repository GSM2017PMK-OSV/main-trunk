"""Структурированные логи (JSON) для Loki / Datadog.

Требует: pip install python-json-logger
"""

from __futrue__ import annotations

import logging
import sys


def setup_logging(level="INFO", json_format=True):
    """Настраивает логирование.

    Parameters
    ----------
    level : str
    json_format : bool
        Если True — JSON-логи (удобно для Loki/Datadog).
    """
    root = logging.getLogger()
    root.setLevel(level)

    # очищаем старые handlers
    for h in list(root.handlers):
        root.removeHandler(h)

    if json_format:
        try:
            from pythonjsonlogger import jsonlogger
            handler = logging.StreamHandler(sys.stdout)
            formatter = jsonlogger.JsonFormatter(
                "%(asctime)s %(levelname)s %(name)s %(message)s",
                rename_fields={
                    "asctime": "timestamp",
                    "levelname": "level",
                    "name": "logger",
                },
            )
            handler.setFormatter(formatter)
            root.addHandler(handler)
        except ImportError:
            # fallback: обычный текстовый формат
            logging.basicConfig(level=level)
    else:
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    return root


def get_logger(name):
    """Возвращает logger."""
    return logging.getLogger(name)


def log_request(logger, endpoint, method, status, duration):
    """Логирует запрос."""
    logger.info(
        "request",
        extra={
            "endpoint": endpoint,
            "method": method,
            "status": status,
            "duration": duration,
        },
    )


def log_planck(logger, function, T, result):
    """Логирует вызов Планка."""
    logger.debug(
        "planck",
        extra={"function": function, "T": T, "result": result},
    )


def log_inverse(logger, method, T_fit, chi2):
    """Логирует обратную задачу."""
    logger.info(
        "inverse",
        extra={"method": method, "T_fit": T_fit, "chi2": chi2},
    )


def log_error(logger, error_type, message):
    """Логирует ошибку."""
    logger.error(
        "error",
        extra={"error_type": error_type, "message": message},
    )
