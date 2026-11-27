"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def latest_koi_manifest(project_root: Path) -> Path:
    manifests = sorted((project_root / "data" / "manifests").glob("koi_cumulative_*.manifest.json"))
    if not manifests:
        pytest.skip("no KOI catalogue snapshot manifest present")
    return manifests[-1]


@pytest.fixture(scope="session")
def kepler_fits_files(project_root: Path) -> list[Path]:
    files = sorted((project_root / "data" / "raw" / "kepler").rglob("*.fits"))
    if not files:
        pytest.skip("no Kepler FITS file present")
    return files


@pytest.fixture(scope="session")
def latest_fits_manifest(project_root: Path) -> Path:
    manifests = sorted((project_root / "data" / "manifests").glob("kepler_fits_*.manifest.json"))
    if not manifests:
        pytest.skip("no Kepler FITS manifest present")
    return manifests[-1]


@pytest.fixture(scope="session")
def load_json() -> Any:
    def _load(path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    return _load
