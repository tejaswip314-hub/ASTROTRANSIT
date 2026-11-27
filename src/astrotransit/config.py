"""Typed access to the project's YAML configuration files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from astrotransit.paths import config_dir


class ConfigError(ValueError):
    """Raised when a configuration file is missing or malformed."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path``.

    Raises:
        ConfigError: if the file is missing, unreadable, or not a mapping.
    """
    resolved = Path(path)
    if not resolved.is_file():
        raise ConfigError(f"configuration file not found: {resolved}")
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {resolved}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{resolved} must contain a YAML mapping")
    return data


def load_config(name: str) -> dict[str, Any]:
    """Load ``config/<name>.yaml`` (``name`` may include the extension)."""
    filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
    return load_yaml(config_dir() / filename)
