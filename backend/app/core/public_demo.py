"""Fail-closed public portfolio demo mode (Phase 23B).

When ``ASTROTRANSIT_PUBLIC_DEMO_MODE=true`` the backend is exposed to
unauthenticated public users (the Vercel + Render portfolio deployment), so
every operation that uploads data, runs expensive analysis/BLS, creates
background jobs, triggers MAST retrieval/downloads, or loads the CNN must
fail closed. This module is the single guard shared by the ASGI upload
middleware, the API routes, and the service layer
(``services/analysis.py`` / ``services/target_retrieval.py``), so no
indirect route or direct service call can bypass it. Health, readiness,
metrics/status, and other read-only metadata endpoints are intentionally
*not* guarded and remain publicly readable.

The code default is ``False`` (local development). Production deployment
must set ``ASTROTRANSIT_PUBLIC_DEMO_MODE=true`` explicitly; see
DEPLOYMENT.md. Disabled operations return a consistent structured HTTP 403
(``error_type="public_demo_mode"``) and never fake success.
"""

from __future__ import annotations

from typing import Any

from .config import settings

PUBLIC_DEMO_MODE_ERROR_TYPE = "public_demo_mode"
PUBLIC_DEMO_MODE_MESSAGE = (
    "This operation is disabled in public demo mode "
    "(ASTROTRANSIT_PUBLIC_DEMO_MODE=true): FITS uploads, analysis/BLS, "
    "target jobs, and MAST retrieval are not available on the public "
    "portfolio deployment. Health, readiness, and model-status endpoints "
    "remain available."
)


class PublicDemoModeDisabled(RuntimeError):
    """Raised when an execution operation is attempted in public demo mode."""

    def __init__(self, operation: str | None = None) -> None:
        self.error_type: str = PUBLIC_DEMO_MODE_ERROR_TYPE
        self.operation: str | None = operation
        self.context: dict[str, Any] = {"public_demo_mode": True}
        if operation:
            self.context["operation"] = operation
        super().__init__(PUBLIC_DEMO_MODE_MESSAGE)


def is_public_demo_mode() -> bool:
    """True when public demo mode is enabled in current settings."""
    return bool(getattr(settings, "public_demo_mode", False))


def require_execution_enabled(operation: str | None = None) -> None:
    """Fail closed: raise :class:`PublicDemoModeDisabled` in public demo mode."""
    if is_public_demo_mode():
        raise PublicDemoModeDisabled(operation)
