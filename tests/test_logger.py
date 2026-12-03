"""Tests for src/logger.py: one logging setup for the whole process."""

import logging

import pytest

from src.logger import configure_logging


@pytest.fixture(autouse=True)
def restore_root_logger():
    """Put the root logger back as it was, so other tests keep pytest's own capture."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def test_unit_console_only_by_default():
    configure_logging("warning")
    root = logging.getLogger()
    assert root.level == logging.WARNING
    assert [type(h) for h in root.handlers] == [logging.StreamHandler]


def test_unit_log_file_gets_lines_and_folder_is_created(tmp_path):
    log_file = tmp_path / "logs" / "pipeline.log"
    configure_logging("INFO", log_file)
    logging.getLogger("src.example").info("Rows: %s", 12)
    for handler in logging.getLogger().handlers:
        handler.flush()
    line = log_file.read_text(encoding="utf-8").strip()
    assert line.endswith("| INFO | src.example | Rows: 12")


def test_unit_calling_twice_does_not_duplicate_handlers(tmp_path):
    configure_logging("INFO", tmp_path / "a.log")
    configure_logging("INFO", tmp_path / "a.log")
    assert len(logging.getLogger().handlers) == 2


def test_unit_unknown_level_raises():
    with pytest.raises(ValueError, match="logging.level"):
        configure_logging("LOUD")


def test_integration_module_logger_follows_level(tmp_path):
    log_file = tmp_path / "run.log"
    configure_logging("ERROR", log_file)
    module_logger = logging.getLogger("src.some_module")
    module_logger.info("hidden")
    module_logger.error("shown")
    for handler in logging.getLogger().handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "shown" in text and "hidden" not in text
