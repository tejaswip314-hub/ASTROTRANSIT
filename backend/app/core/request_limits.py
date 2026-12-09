"""Request-size guard enforced before the request body is buffered.

FastAPI/Starlette parses multipart uploads before endpoint code runs, so a
``Content-Length`` check in the endpoint alone is too late. This pure-ASGI
middleware rejects oversized upload requests up front (413 with the same
structured error shape as the routes) while letting everything else pass
through untouched. The endpoint additionally performs a bounded read as a
backstop, and the analysis service keeps its own size validation.
"""

from __future__ import annotations

import json
from collections.abc import MutableMapping
from typing import Any

from .config import settings
from .public_demo import (
    PUBLIC_DEMO_MODE_ERROR_TYPE,
    PUBLIC_DEMO_MODE_MESSAGE,
    is_public_demo_mode,
)

# Multipart framing (boundaries/headers) needs a small allowance above the
# payload limit itself.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024

_UPLOAD_PATHS = {"/api/v1/analysis/fits", "/api/v1/predict"}

# Execution-triggering POST prefixes also rejected in public demo mode
# (Phase 23B): synchronous target analysis and async target-job creation
# live under /api/v1/analysis/targets/{kepid}[...]. Route- and
# service-layer guards backstop this earliest check.
_EXECUTION_POST_PREFIX = "/api/v1/analysis/targets/"


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    for key, value in headers:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class UploadSizeLimitMiddleware:
    """Reject POST uploads whose declared length exceeds the configured cap."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def _send_json(self, send: Any, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(
        self, scope: MutableMapping[str, Any], receive: Any, send: Any
    ) -> None:
        # Phase 23B: in public demo mode reject every execution-triggering
        # POST before the body is buffered/parsed (fail closed, structured
        # 403 identical in shape to the route-layer error).
        if (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and is_public_demo_mode()
            and (
                scope.get("path") in _UPLOAD_PATHS
                or str(scope.get("path", "")).startswith(_EXECUTION_POST_PREFIX)
            )
        ):
            await self._send_json(
                send,
                403,
                {
                    "detail": PUBLIC_DEMO_MODE_MESSAGE,
                    "error_type": PUBLIC_DEMO_MODE_ERROR_TYPE,
                    "context": {"public_demo_mode": True},
                },
            )
            return
        if (
            scope.get("type") == "http"
            and scope.get("method") == "POST"
            and scope.get("path") in _UPLOAD_PATHS
        ):
            limit = int(settings.max_upload_bytes) + _MULTIPART_OVERHEAD_BYTES
            raw_length = _header(scope.get("headers") or [], b"content-length")
            if raw_length is not None:
                try:
                    declared = int(raw_length)
                except ValueError:
                    declared = -1
                if declared > limit:
                    body = json.dumps(
                        {
                            "detail": (
                                "Uploaded file exceeds the maximum allowed size "
                                f"({settings.max_upload_bytes} bytes)."
                            ),
                            "error_type": "upload_too_large",
                            "context": {
                                "max_upload_bytes": int(settings.max_upload_bytes)
                            },
                        }
                    ).encode("utf-8")
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 413,
                            "headers": [
                                (b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii")),
                            ],
                        }
                    )
                    await send({"type": "http.response.body", "body": body})
                    return
        await self._app(scope, receive, send)
