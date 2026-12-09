"""ASTROTRANSIT FastAPI backend.

Exposes verified local artifacts and (when available) model inference.
Run from project root:
    uvicorn backend.app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project src is importable when running from repo root.
_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from .api.routes import router  # noqa: E402
from .core.config import settings  # noqa: E402
from .core.request_limits import UploadSizeLimitMiddleware  # noqa: E402

logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Read-only API for verified ASTROTRANSIT artifacts and inference.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
# Reject oversized uploads from Content-Length before body buffering.
app.add_middleware(UploadSizeLimitMiddleware)

app.include_router(router, prefix=settings.api_prefix)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": settings.app_name, "version": settings.app_version, "docs": "/docs"}
