"""Versioned, atomic, machine-readable pilot manifests.

No secrets or authentication tokens must be stored.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def base_manifest(manifest_type: str, *, schema_version: str = SCHEMA_VERSION) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "manifest_type": manifest_type,
        "created_utc": utc_now_iso(),
    }


def write_selection_manifest(path: Path, data: dict[str, Any]) -> Path:
    payload = base_manifest("pilot_selection")
    payload.update(data)
    return atomic_write_json(path, payload)


def write_availability_manifest(path: Path, data: dict[str, Any]) -> Path:
    payload = base_manifest("mast_availability")
    payload.update(data)
    return atomic_write_json(path, payload)


def write_download_manifest(path: Path, data: dict[str, Any]) -> Path:
    payload = base_manifest("download")
    payload.update(data)
    return atomic_write_json(path, payload)


def write_processing_manifest(path: Path, data: dict[str, Any]) -> Path:
    payload = base_manifest("processing")
    payload.update(data)
    return atomic_write_json(path, payload)


def read_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"manifest must be a JSON object: {path}")
    return data