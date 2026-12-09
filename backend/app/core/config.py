"""Backend configuration rooted in the existing ASTROTRANSIT project."""

from __future__ import annotations

from pydantic import BaseModel

from astrotransit.paths import data_dir, manifests_dir, models_dir, project_root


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

    # Local Vite dev server origins
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]


settings = Settings()
