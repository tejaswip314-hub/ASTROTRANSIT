"""Backend configuration rooted in the existing ASTROTRANSIT project."""

from __future__ import annotations

from pydantic import BaseModel

from astrotransit.paths import data_dir, manifests_dir, models_dir, project_root

MAST_CACHE_DIR = str(data_dir("cache", "mast_downloads"))


class Settings(BaseModel):
    app_name: str = "ASTROTRANSIT API"
    app_version: str = "0.1.0"
    api_prefix: str = "/api/v1"
    project_root: str = str(project_root())
    manifests_dir: str = str(manifests_dir())
    models_dir: str = str(models_dir())
    data_dir: str = str(data_dir())

    # Upload policy (backend API). FITS files only; size bounded for safety.
    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MB
    allowed_fits_suffixes: list[str] = [".fits"]

    # Public MAST retrieval (explicit user-initiated single-target action only).
    # This is not bulk-download authorization.
    mast_public_retrieval_enabled: bool = True
    mast_max_products_per_target: int = 20
    mast_max_concurrent_jobs: int = 1
    mast_download_timeout_s: float = 180.0
    mast_query_timeout_s: float = 60.0
    mast_cache_dir: str = MAST_CACHE_DIR

    # Local Vite dev server origins
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        # Vite dev server port configured in frontend/vite.config.ts (Phase 16, D15-4).
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


settings = Settings()
