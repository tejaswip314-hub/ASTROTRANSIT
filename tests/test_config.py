"""Configuration file tests."""

from __future__ import annotations

import pytest

from astrotransit.config import ConfigError, load_config


@pytest.mark.parametrize("name", ["data", "model", "training", "serving"])
def test_configs_load_as_mappings(name: str) -> None:
    config = load_config(name)
    assert isinstance(config, dict)
    assert config


def test_label_decision_d001_approved() -> None:
    """D-001 is approved: koi_pdisposition is the label source."""
    config = load_config("data")
    assert config["catalogue"]["disposition_field"] == "koi_pdisposition"
    assert config["catalogue"]["label_mapping_config"] == "config/label_mapping.yaml"
    label_policy = load_config("label_mapping")
    assert label_policy["decision_id"] == "D-001"
    assert label_policy["source_field"] == "koi_pdisposition"


def test_required_data_keys_present() -> None:
    config = load_config("data")
    for section in ("catalogue", "mast", "quality", "normalisation", "segmentation", "split"):
        assert section in config


def test_missing_config_raises() -> None:
    with pytest.raises(ConfigError):
        load_config("does_not_exist")
