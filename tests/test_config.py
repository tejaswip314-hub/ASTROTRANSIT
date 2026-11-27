"""Configuration file tests."""

from __future__ import annotations

import pytest

from astrotransit.config import ConfigError, load_config


@pytest.mark.parametrize("name", ["data", "model", "training", "serving"])
def test_configs_load_as_mappings(name: str) -> None:
    config = load_config(name)
    assert isinstance(config, dict)
    assert config


def test_label_decision_remains_open() -> None:
    """D-001 must not be resolved by a configuration default."""
    config = load_config("data")
    assert config["catalogue"]["disposition_field"] is None


def test_required_data_keys_present() -> None:
    config = load_config("data")
    for section in ("catalogue", "mast", "quality", "normalisation", "segmentation", "split"):
        assert section in config


def test_missing_config_raises() -> None:
    with pytest.raises(ConfigError):
        load_config("does_not_exist")
