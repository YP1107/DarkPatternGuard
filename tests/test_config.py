import pytest
from src import config


def test_missing_password_raises(monkeypatch):
    monkeypatch.setattr(config, "DB_PASSWORD", "")
    with pytest.raises(RuntimeError, match="DB_PASSWORD"):
        config.require_db_settings()


def test_complete_settings_pass(monkeypatch):
    monkeypatch.setattr(config, "DB_PASSWORD", "x")
    config.require_db_settings()