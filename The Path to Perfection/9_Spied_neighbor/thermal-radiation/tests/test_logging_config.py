import logging

from thermal_radiation import logging_config


def test_setup_logging_json():
    root = logging_config.setup_logging(level="INFO", json_format=True)
    assert root.level == logging.INFO


def test_get_logger():
    logger = logging_config.get_logger("test")
    assert logger.name == "test"


def test_log_request():
    logger = logging_config.get_logger("test")
    logging_config.log_request(logger, "/spectrum", "POST", 200, 0.05)


def test_log_error():
    logger = logging_config.get_logger("test")
    logging_config.log_error(logger, "ValueError", "test error")
