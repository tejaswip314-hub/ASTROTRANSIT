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

# Multipart framing (boundaries/headers) needs a small allowance above the
# payload limit itself.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024

_UPLOAD_PATHS = {"/api/v1/analysis/fits", "/api/v1/predict"}


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    for key, value in headers:
        if key.lower() == name:
            return value.decode("latin-1")
    return None


class UploadSizeLimitMiddleware:
    """Reject POST uploads whose declared length exceeds the configured cap."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(
        self, scope: MutableMapping[str, Any], receive: Any, send: Any
    ) -> None:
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
