"""Stage 1 tests: flypong.logging_util.get_logger."""

import logging

from flypong.logging_util import get_logger


def test_get_logger_returns_logger():
    logger = get_logger("flypong.test.skeleton")
    assert isinstance(logger, logging.Logger)


def test_logs_at_info_without_error(capfd):
    logger = get_logger("flypong.test.info_smoke")
    logger.info("stage 1 logging smoke test")
    captured = capfd.readouterr()
    assert "stage 1 logging smoke test" in captured.err
    assert "INFO" in captured.err


def test_level_from_env(monkeypatch):
    monkeypatch.setenv("FLYPONG_LOG", "DEBUG")
    logger = get_logger("flypong.test.env_debug")
    assert logger.level == logging.DEBUG


def test_invalid_env_level_falls_back_to_info(monkeypatch):
    monkeypatch.setenv("FLYPONG_LOG", "NOT_A_LEVEL")
    logger = get_logger("flypong.test.env_bad")
    assert logger.level == logging.INFO
