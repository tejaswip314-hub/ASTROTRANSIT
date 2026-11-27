"""Filesystem locations resolved from a single project root.

No module may hardcode a machine-specific absolute path. The root is either
provided through ``ASTROTRANSIT_ROOT`` or discovered from this file's location.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the repository root."""
    override = os.environ.get("ASTROTRANSIT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    """Return the directory holding YAML configuration files."""
    return project_root() / "config"


def data_dir(*parts: str) -> Path:
    """Return a path inside the data directory (optionally nested)."""
    override = os.environ.get("ASTROTRANSIT_DATA_DIR")
    base = Path(override).expanduser().resolve() if override else project_root() / "data"
    return base.joinpath(*parts)


def manifests_dir() -> Path:
    """Return the provenance manifest directory."""
    return data_dir("manifests")


def models_dir() -> Path:
    """Return the model artefact directory."""
    override = os.environ.get("ASTROTRANSIT_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "models"


def reports_dir(*parts: str) -> Path:
    """Return a path inside the reports directory."""
    return project_root().joinpath("reports", *parts)
