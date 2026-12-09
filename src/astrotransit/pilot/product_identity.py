"""Independent product identity validation for Kepler MAST products.

Identity must not be inferred from an enclosing manifest object's KEPID alone.
"""

from __future__ import annotations

import re
from typing import Any

_KEPLER_PRODUCT_RE = re.compile(r"kplr(?P<kepid>\d{9})[-_.]", re.IGNORECASE)


class ProductIdentityError(ValueError):
    """Raised when a product identity is missing, conflicting, or mismatched."""

    def __init__(self, message: str, *, status: str, detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.detail = detail or {}


def parse_kepid_from_text(text: Any) -> int | None:
    if text is None:
        return None
    s = str(text)
    m = _KEPLER_PRODUCT_RE.search(s)
    if not m:
        return None
    try:
        return int(m.group("kepid"))
    except Exception:
        return None


def extract_product_identity(product: dict[str, Any]) -> dict[str, Any]:
    filename = product.get("productFilename")
    uri = product.get("dataURI")
    filename_kepid = parse_kepid_from_text(filename)
    uri_kepid = parse_kepid_from_text(uri)
    return {
        "filename_kepid": filename_kepid,
        "uri_kepid": uri_kepid,
        "filename": filename,
        "dataURI": uri,
    }


def validate_product_identity(
    requested_kepid: int | None, product: dict[str, Any]
) -> dict[str, Any]:
    ids = extract_product_identity(product)
    fk = ids["filename_kepid"]
    uk = ids["uri_kepid"]
    requested = int(requested_kepid) if requested_kepid is not None else None

    if fk is None and uk is None:
        status = "missing_or_unparseable_identity"
        product_kepid = None
    elif fk is not None and uk is not None and fk != uk:
        status = "conflicting_identity"
        product_kepid = None
    else:
        product_kepid = fk if fk is not None else uk
        if requested is None:
            status = "requested_kepid_missing"
        elif product_kepid == requested:
            status = "match"
        else:
            status = "mismatch"

    return {
        "status": status,
        "requested_kepid": requested,
        "product_kepid": product_kepid,
        "filename_kepid": fk,
        "uri_kepid": uk,
    }


def require_product_identity_match(
    requested_kepid: int,
    product: dict[str, Any],
    *,
    source: str = "product",
) -> dict[str, Any]:
    """Revalidate product identity and raise unless it matches requested KEPID.

    Identity annotations are ignored; validation is computed from filename/dataURI.
    """
    if not isinstance(product, dict):
        raise ProductIdentityError(
            f"{source}: product record is not an object; identity cannot be validated",
            status="missing_or_unparseable_identity",
            detail={"requested_kepid": int(requested_kepid)},
        )

    ident = validate_product_identity(requested_kepid, product)
    if ident["status"] != "match":
        raise ProductIdentityError(
            f"{source}: product identity {ident['status']} for requested KEPID "
            f"{int(requested_kepid)} (filename_kepid={ident['filename_kepid']}, "
            f"uri_kepid={ident['uri_kepid']}, product_kepid={ident['product_kepid']})",
            status=ident["status"],
            detail=ident,
        )
    return ident


def filter_identity_matching_products(
    requested_kepid: int,
    products: list[Any],
    *,
    source: str = "manifest products",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (matching, rejected) after independent identity revalidation.

    Rejected includes missing/conflicting/mismatch/unparseable/malformed records.
    Existing identity_status annotations are ignored for safety.
    """
    matching: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for idx, prod in enumerate(products):
        if not isinstance(prod, dict):
            rejected.append(
                {
                    "index": idx,
                    "status": "missing_or_unparseable_identity",
                    "reason": "product record is not an object",
                    "product": prod,
                    "source": source,
                }
            )
            continue
        ident = validate_product_identity(requested_kepid, prod)
        if ident["status"] == "match":
            matching.append(prod)
        else:
            rejected.append(
                {
                    "index": idx,
                    "status": ident["status"],
                    "identity": ident,
                    "productFilename": prod.get("productFilename"),
                    "dataURI": prod.get("dataURI"),
                    "source": source,
                }
            )
    return matching, rejected


def select_downloadable_products_for_kepid(
    requested_kepid: int,
    products: list[Any],
    *,
    source: str = "manifest products",
) -> list[dict[str, Any]]:
    """Select only products safe for download/processing for requested KEPID.

    Fail-closed rules:
    - Product identity is independently revalidated from filename/dataURI.
    - Missing, conflicting, mismatched, or unparseable identity is excluded.
    - Existing identity_status annotations are ignored (not trusted).
    - Manifests without identity annotations are handled by explicit revalidation.
    """
    matching, _rejected = filter_identity_matching_products(
        int(requested_kepid), products, source=source
    )
    # Additional defensive guard: only products whose revalidated status is match.
    safe: list[dict[str, Any]] = []
    for prod in matching:
        ident = validate_product_identity(int(requested_kepid), prod)
        if ident["status"] == "match":
            safe.append(prod)
    return safe