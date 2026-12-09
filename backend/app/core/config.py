"""Backend configuration rooted in the existing ASTROTRANSIT project.

Configuration is environment-driven (Phase 22). Every ``ASTROTRANSIT_*``
variable actually consumed by the backend is parsed in :func:`load_settings`
with explicit validation and clear errors; unset variables fall back to the
safe local-development defaults below. Invalid values (including wildcard
CORS origins) fail fast at startup rather than being silently ignored.

``ASTROTRANSIT_ROOT`` / ``ASTROTRANSIT_DATA_DIR`` / ``ASTROTRANSIT_MODEL_DIR``
are consumed by :mod:`astrotransit.paths` and are not re-parsed here.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from urllib.parse import urlparse

from pydantic import BaseModel, field_validator

from astrotransit.paths import data_dir, manifests_dir, models_dir, project_root

MAST_CACHE_DIR = str(data_dir("cache", "mast_downloads"))

_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_UPLOAD_BYTES_CAP = 512 * 1024 * 1024


class Settings(BaseModel):
    app_name: str = "ASTROTRANSIT API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    project_root: str = str(project_root())
    manifests_dir: str = str(manifests_dir())
    models_dir: str = str(models_dir())
    data_dir: str = str(data_dir())
    log_level: str = "INFO"

    # Upload policy (backend API). FITS files only; size bounded for safety.
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MB
    allowed_fits_suffixes: list[str] = [".fits"]

    # Public portfolio demo mode (Phase 23B). When true, expensive /
    # outbound operations (FITS upload analysis, BLS, target jobs, MAST
    # retrieval) are disabled at the middleware, route, and service layers
    # with a structured HTTP 403; health/readiness/metrics and other
    # read-only metadata remain available. Code default is false (local
    # development); production (Render) MUST set
    # ASTROTRANSIT_PUBLIC_DEMO_MODE=true explicitly — see DEPLOYMENT.md.
    public_demo_mode: bool = False

    # Public MAST retrieval (explicit user-initiated single-target action only).
    # This is not bulk-download authorization.
    mast_public_retrieval_enabled: bool = True
    mast_max_products_per_target: int = 20
    mast_max_concurrent_jobs: int = 1
    mast_download_timeout_s: float = 180.0
    mast_query_timeout_s: float = 60.0
    mast_cache_dir: str = MAST_CACHE_DIR

    # Bounded in-process job/analysis storage (lost on restart; see DEPLOYMENT.md).
    max_active_target_jobs: int = 2
    max_stored_target_jobs: int = 100
    max_stored_analyses: int = 200

    # Optional serving-checkpoint overrides. Unset = repository default
    # (Phase 5 checkpoint path and pinned SHA-256 from
    # astrotransit.models.astronet_inference). See services/model_status.py.
    serving_checkpoint_path: str | None = None
    serving_checkpoint_sha256: str | None = None

    # Local Vite dev server origins (explicit allowlist; never wildcard).
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        # Vite dev server port configured in frontend/vite.config.ts (Phase 16, D15-4).
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    @field_validator("cors_origins")
    @classmethod
    def _validate_cors_origins(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for origin in value:
            origin = str(origin).strip().rstrip("/")
            if not origin:
                continue
            if "*" in origin:
                raise ValueError(
                    "Wildcard CORS origins are not allowed; configure explicit "
                    f"origins (got {origin!r})."
                )
            parsed = urlparse(origin)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    f"Invalid CORS origin {origin!r}: expected e.g. https://example.org"
                )
            cleaned.append(origin)
        if not cleaned:
            raise ValueError("At least one CORS origin must be configured.")
        return cleaned

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = str(value).strip().upper()
        if level not in _LOG_LEVELS:
            raise ValueError(
                f"Invalid log_level {value!r}: expected one of {sorted(_LOG_LEVELS)}."
            )
        return level

    @field_validator("max_upload_bytes")
    @classmethod
    def _validate_max_upload_bytes(cls, value: int) -> int:
        if not (0 < int(value) <= _MAX_UPLOAD_BYTES_CAP):
            raise ValueError(
                f"max_upload_bytes must be between 1 and {_MAX_UPLOAD_BYTES_CAP}."
            )
        return int(value)

    @field_validator(
        "mast_max_products_per_target",
        "mast_max_concurrent_jobs",
        "max_active_target_jobs",
        "max_stored_target_jobs",
        "max_stored_analyses",
    )
    @classmethod
    def _validate_positive_counts(cls, value: int) -> int:
        if int(value) < 1:
            raise ValueError("count settings must be >= 1.")
        return int(value)

    @field_validator("mast_download_timeout_s", "mast_query_timeout_s")
    @classmethod
    def _validate_positive_timeouts(cls, value: float) -> float:
        if float(value) <= 0:
            raise ValueError("timeout settings must be > 0.")
        return float(value)

    @field_validator("serving_checkpoint_sha256")
    @classmethod
    def _validate_serving_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().lower()
        if not _SHA256_RE.match(normalized):
            raise ValueError(
                "serving_checkpoint_sha256 must be a 64-character hex SHA-256."
            )
        return normalized


def _parse_bool(name: str, raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in {"true", "1", "yes", "on"}:
        return True
    if lowered in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r} (expected true/false).")


def _parse_int(name: str, raw: str) -> int:
    try:
        return int(raw.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}.") from exc


def _parse_float(name: str, raw: str) -> float:
    try:
        return float(raw.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid number for {name}: {raw!r}.") from exc


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build settings from ``ASTROTRANSIT_*`` environment variables.

    Unset variables keep the class defaults (local development). Any
    malformed value raises ``ValueError`` naming the variable, so the
    process fails clearly at startup instead of running misconfigured.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    overrides: dict[str, object] = {}

    def _get(name: str) -> str | None:
        raw = source.get(name)
        if raw is None or raw.strip() == "":
            return None
        return raw

    if (raw := _get("ASTROTRANSIT_CORS_ORIGINS")) is not None:
        overrides["cors_origins"] = [part for part in raw.split(",") if part.strip()]
    if (raw := _get("ASTROTRANSIT_LOG_LEVEL")) is not None:
        overrides["log_level"] = raw
    if (raw := _get("ASTROTRANSIT_MAX_UPLOAD_BYTES")) is not None:
        overrides["max_upload_bytes"] = _parse_int("ASTROTRANSIT_MAX_UPLOAD_BYTES", raw)
    if (raw := _get("ASTROTRANSIT_PUBLIC_DEMO_MODE")) is not None:
        overrides["public_demo_mode"] = _parse_bool(
            "ASTROTRANSIT_PUBLIC_DEMO_MODE", raw
        )
    if (raw := _get("ASTROTRANSIT_MAST_RETRIEVAL_ENABLED")) is not None:
        overrides["mast_public_retrieval_enabled"] = _parse_bool(
            "ASTROTRANSIT_MAST_RETRIEVAL_ENABLED", raw
        )
    if (raw := _get("ASTROTRANSIT_MAST_MAX_PRODUCTS_PER_TARGET")) is not None:
        overrides["mast_max_products_per_target"] = _parse_int(
            "ASTROTRANSIT_MAST_MAX_PRODUCTS_PER_TARGET", raw
        )
    if (raw := _get("ASTROTRANSIT_MAST_MAX_CONCURRENT_JOBS")) is not None:
        overrides["mast_max_concurrent_jobs"] = _parse_int(
            "ASTROTRANSIT_MAST_MAX_CONCURRENT_JOBS", raw
        )
    if (raw := _get("ASTROTRANSIT_MAST_DOWNLOAD_TIMEOUT_S")) is not None:
        overrides["mast_download_timeout_s"] = _parse_float(
            "ASTROTRANSIT_MAST_DOWNLOAD_TIMEOUT_S", raw
        )
    if (raw := _get("ASTROTRANSIT_MAST_QUERY_TIMEOUT_S")) is not None:
        overrides["mast_query_timeout_s"] = _parse_float(
            "ASTROTRANSIT_MAST_QUERY_TIMEOUT_S", raw
        )
    if (raw := _get("ASTROTRANSIT_MAST_CACHE_DIR")) is not None:
        overrides["mast_cache_dir"] = raw.strip()
    if (raw := _get("ASTROTRANSIT_MAX_ACTIVE_TARGET_JOBS")) is not None:
        overrides["max_active_target_jobs"] = _parse_int(
            "ASTROTRANSIT_MAX_ACTIVE_TARGET_JOBS", raw
        )
    if (raw := _get("ASTROTRANSIT_MAX_STORED_TARGET_JOBS")) is not None:
        overrides["max_stored_target_jobs"] = _parse_int(
            "ASTROTRANSIT_MAX_STORED_TARGET_JOBS", raw
        )
    if (raw := _get("ASTROTRANSIT_MAX_STORED_ANALYSES")) is not None:
        overrides["max_stored_analyses"] = _parse_int(
            "ASTROTRANSIT_MAX_STORED_ANALYSES", raw
        )
    if (raw := _get("ASTROTRANSIT_SERVING_CHECKPOINT")) is not None:
        overrides["serving_checkpoint_path"] = raw.strip()
    if (raw := _get("ASTROTRANSIT_SERVING_CHECKPOINT_SHA256")) is not None:
        overrides["serving_checkpoint_sha256"] = raw.strip()
    return Settings(**overrides)  # type: ignore[arg-type]


settings = load_settings()
