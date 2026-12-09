"""Audit MAST availability manifest for 30-KEPID pilot (offline, deterministic).

No live MAST queries, no downloads, no raw data modification.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from astrotransit.pilot.product_identity import validate_product_identity

AUDIT_VERSION = "1.0"
APPROVED_PRODUCT_SCOPE = {
    "productType": "SCIENCE",
    "productSubGroupDescription": "LLC",
}
REQUIRED_PRODUCT_METADATA_FIELDS = [
    "productFilename",
    "dataURI",
    "obs_id",
    "productType",
    "productSubGroupDescription",
    "size",
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_approved_llc_science_product(product: dict[str, Any]) -> bool:
    return (
        str(product.get("productType", "")).upper() == "SCIENCE"
        and str(product.get("productSubGroupDescription", "")).upper() == "LLC"
    )


def _product_key(product: dict[str, Any]) -> str:
    return "|".join(
        [
            str(product.get("dataURI", "")),
            str(product.get("productFilename", "")),
            str(product.get("obs_id", "")),
            str(product.get("quarter", "")),
        ]
    )


def audit_availability_manifest(
    manifest_path: str | Path,
    *,
    audit_timestamp_utc: str | None = None,
) -> dict[str, Any]:
    path = Path(manifest_path)
    raw = path.read_bytes()
    manifest_sha256 = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw.decode("utf-8"))

    results = manifest.get("results")
    manifest_issues: list[dict[str, Any]] = []
    if not isinstance(results, list):
        manifest_issues.append(
            {
                "severity": "error",
                "type": "malformed_manifest",
                "detail": "manifest.results is missing or not a list",
            }
        )
        results = []

    per_target = []
    seen_kepids: set[int] = set()
    duplicate_kepids: list[int] = []
    status_counts = {"ok": 0, "error": 0, "missing": 0, "other": 0, "malformed": 0}

    for i, entry in enumerate(results):
        record_issues: list[dict[str, Any]] = []
        if not isinstance(entry, dict):
            status_counts["malformed"] += 1
            per_target.append(
                {
                    "index": i,
                    "kepid": None,
                    "query_status": "malformed",
                    "n_products": 0,
                    "n_llc_science_products": 0,
                    "n_distinct_quarters": 0,
                    "distinct_quarters": [],
                    "missing_quarter_product_count": 0,
                    "missing_quarter_products": [],
                    "duplicate_product_count": 0,
                    "duplicate_products": [],
                    "duplicate_target_quarter_counts": [],
                    "unexpected_product_count": 0,
                    "unexpected_products": [],
                    "zero_usable_llc_products": False,
                    "product_metadata_completeness": {
                        f: {"present": 0, "missing": 0}
                        for f in REQUIRED_PRODUCT_METADATA_FIELDS
                    },
                    "record_issues": [
                        {
                            "severity": "error",
                            "type": "malformed_record",
                            "detail": "entry is not an object",
                        }
                    ],
                }
            )
            continue

        kepid_raw = entry.get("kepid")
        try:
            kepid = int(kepid_raw)
        except Exception:
            kepid = None
            record_issues.append(
                {
                    "severity": "error",
                    "type": "malformed_kepid",
                    "detail": f"invalid kepid: {kepid_raw!r}",
                }
            )

        if kepid is not None:
            if kepid in seen_kepids:
                duplicate_kepids.append(kepid)
                record_issues.append(
                    {
                        "severity": "error",
                        "type": "duplicate_kepid",
                        "detail": f"duplicate kepid {kepid}",
                    }
                )
            seen_kepids.add(kepid)

        query_status = entry.get("query_status")
        if query_status == "ok":
            status_counts["ok"] += 1
        elif query_status == "error":
            status_counts["error"] += 1
        elif query_status in (None, "missing"):
            status_counts["missing"] += 1
            record_issues.append(
                {
                    "severity": "warning",
                    "type": "missing_query_status",
                    "detail": "query_status missing or missing",
                }
            )
        else:
            status_counts["other"] += 1
            record_issues.append(
                {
                    "severity": "warning",
                    "type": "unexpected_query_status",
                    "detail": str(query_status),
                }
            )

        products = entry.get("products", [])
        if not isinstance(products, list):
            record_issues.append(
                {
                    "severity": "error",
                    "type": "malformed_products",
                    "detail": "products is not a list",
                }
            )
            products = []

        product_keys_seen: set[str] = set()
        duplicate_products = []
        unexpected_products = []
        metadata_completeness = {
            f: {"present": 0, "missing": 0} for f in REQUIRED_PRODUCT_METADATA_FIELDS
        }
        missing_quarter_products = []
        identity_issues = []
        identity_status_counts = {
            "match": 0,
            "mismatch": 0,
            "conflicting_identity": 0,
            "missing_or_unparseable_identity": 0,
            "requested_kepid_missing": 0,
        }
        matching_products: list[dict[str, Any]] = []

        for pidx, prod in enumerate(products):
            if not isinstance(prod, dict):
                record_issues.append(
                    {
                        "severity": "error",
                        "type": "malformed_product_record",
                        "detail": f"product index {pidx} is not an object",
                    }
                )
                continue
            pkey = _product_key(prod)
            if pkey in product_keys_seen:
                duplicate_products.append(
                    {"index": pidx, "key": pkey, "quarter": prod.get("quarter")}
                )
            product_keys_seen.add(pkey)

            ident = validate_product_identity(kepid, prod)
            istatus = ident["status"]
            identity_status_counts[istatus] = identity_status_counts.get(istatus, 0) + 1
            if istatus != "match":
                identity_issues.append(
                    {
                        "index": pidx,
                        "status": istatus,
                        "requested_kepid": ident["requested_kepid"],
                        "product_kepid": ident["product_kepid"],
                        "filename_kepid": ident["filename_kepid"],
                        "uri_kepid": ident["uri_kepid"],
                        "productFilename": prod.get("productFilename"),
                        "dataURI": prod.get("dataURI"),
                        "quarter": prod.get("quarter"),
                    }
                )
            else:
                matching_products.append(prod)

            approved = _is_approved_llc_science_product(prod)
            if not approved:
                unexpected_products.append(
                    {
                        "index": pidx,
                        "productType": prod.get("productType"),
                        "productSubGroupDescription": prod.get("productSubGroupDescription"),
                        "dataURI": prod.get("dataURI"),
                        "identity_status": istatus,
                    }
                )

            q = prod.get("quarter")
            if q is None or q == "":
                missing_quarter_products.append(
                    {
                        "index": pidx,
                        "dataURI": prod.get("dataURI"),
                        "identity_status": istatus,
                    }
                )
            else:
                try:
                    int(q)
                except Exception:
                    record_issues.append(
                        {
                            "severity": "warning",
                            "type": "invalid_quarter_value",
                            "detail": f"product {pidx} quarter={q!r}",
                        }
                    )

            for field in REQUIRED_PRODUCT_METADATA_FIELDS:
                val = prod.get(field)
                if val is None or val == "":
                    metadata_completeness[field]["missing"] += 1
                else:
                    metadata_completeness[field]["present"] += 1

        # Requested-target counts use ONLY identity-matching products.
        quarter_values = []
        for prod in matching_products:
            q = prod.get("quarter")
            if q is not None and q != "":
                try:
                    quarter_values.append(int(q))
                except Exception:
                    pass
        distinct_quarters = sorted(set(quarter_values))

        by_quarter: dict[str, int] = {}
        for prod in matching_products:
            q = prod.get("quarter")
            key = str(q)
            by_quarter[key] = by_quarter.get(key, 0) + 1
        duplicate_target_quarters = [
            {"quarter": q, "product_count": c}
            for q, c in sorted(by_quarter.items(), key=lambda x: str(x[0]))
            if c > 1
        ]

        llc_science_count = sum(
            1 for p in matching_products if _is_approved_llc_science_product(p)
        )
        zero_usable_llc = query_status == "ok" and llc_science_count == 0

        per_target.append(
            {
                "kepid": kepid,
                "query_status": query_status,
                "n_products_total": len([p for p in products if isinstance(p, dict)]),
                "n_products_identity_match": len(matching_products),
                "n_llc_science_products": llc_science_count,
                "n_distinct_quarters": len(distinct_quarters),
                "distinct_quarters": distinct_quarters,
                "missing_quarter_product_count": len(missing_quarter_products),
                "missing_quarter_products": missing_quarter_products,
                "duplicate_product_count": len(duplicate_products),
                "duplicate_products": duplicate_products,
                "duplicate_target_quarter_counts": duplicate_target_quarters,
                "unexpected_product_count": len(unexpected_products),
                "unexpected_products": unexpected_products,
                "zero_usable_llc_products": zero_usable_llc,
                "identity_status_counts": identity_status_counts,
                "identity_issues": identity_issues,
                "product_metadata_completeness": metadata_completeness,
                "record_issues": record_issues,
            }
        )

    per_target_sorted = sorted(per_target, key=lambda r: (r["kepid"] is None, r["kepid"] or -1))
    total_targets = len(per_target_sorted)
    unique_kepids = len({r["kepid"] for r in per_target_sorted if r["kepid"] is not None})

    identity_totals = {
        "match": 0,
        "mismatch": 0,
        "conflicting_identity": 0,
        "missing_or_unparseable_identity": 0,
        "requested_kepid_missing": 0,
    }
    for r in per_target_sorted:
        for k, v in r.get("identity_status_counts", {}).items():
            identity_totals[k] = identity_totals.get(k, 0) + int(v)

    summary = {
        "total_targets": total_targets,
        "unique_kepids": unique_kepids,
        "query_status_counts": status_counts,
        "product_identity_status_counts": identity_totals,
        "targets_with_identity_issues": sum(
            1 for r in per_target_sorted if r.get("identity_issues")
        ),
        "targets_with_zero_usable_llc_products": sum(
            1 for r in per_target_sorted if r["zero_usable_llc_products"]
        ),
        "targets_with_duplicate_products": sum(
            1 for r in per_target_sorted if r["duplicate_product_count"] > 0
        ),
        "targets_with_duplicate_target_quarters": sum(
            1 for r in per_target_sorted if r["duplicate_target_quarter_counts"]
        ),
        "targets_with_missing_quarter_metadata": sum(
            1 for r in per_target_sorted if r["missing_quarter_product_count"] > 0
        ),
        "targets_with_unexpected_products": sum(
            1 for r in per_target_sorted if r["unexpected_product_count"] > 0
        ),
        "targets_with_malformed_or_inconsistent_records": sum(
            1 for r in per_target_sorted if r["record_issues"]
        ),
        "duplicate_kepids": sorted(set(duplicate_kepids)),
        "manifest_issues": manifest_issues,
    }

    report = {
        "audit_type": "mast_availability_audit",
        "audit_version": AUDIT_VERSION,
        "audit_timestamp_utc": audit_timestamp_utc
        or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_manifest_path": str(path),
        "input_manifest_sha256": manifest_sha256,
        "approved_product_scope": APPROVED_PRODUCT_SCOPE,
        "summary": summary,
        "per_target": per_target_sorted,
        "limitations": [
            "A successful MAST query does not imply complete quarter coverage for a target.",
            "Quarter coverage is not expected to be identical across targets.",
            "Query errors are reported as errors, not as evidence of data unavailability.",
            (
                "Product identity is validated independently from productFilename/dataURI; "
                "enclosing requested KEPID is not trusted as identity."
            ),
            (
                "Mismatched, conflicting, or missing/unparseable identity records are preserved "
                "in audit output but excluded from requested-target usable LLC/quarter counts "
                "and not reassigned."
            ),
            "No live MAST queries were performed; audit is based solely on the input manifest.",
            "No FITS files were downloaded or verified in this audit.",
        ],
        "configuration": {
            "required_product_metadata_fields": REQUIRED_PRODUCT_METADATA_FIELDS,
            "approved_product_scope": APPROVED_PRODUCT_SCOPE,
        },
    }
    return report


def write_audit_reports(
    report: dict[str, Any], out_dir: str | Path, base_name: str
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{base_name}.json"
    md_path = out / f"{base_name}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# MAST Availability Audit — {report['audit_timestamp_utc']}",
        "",
        f"- Input manifest: `{report['input_manifest_path']}`",
        f"- Input manifest SHA-256: `{report['input_manifest_sha256']}`",
        f"- Audit version: `{report['audit_version']}`",
        "",
        "## Summary",
        "",
        f"- Total targets: {s['total_targets']}",
        f"- Unique KEPIDs: {s['unique_kepids']}",
        f"- Query status counts: {json.dumps(s['query_status_counts'], sort_keys=True)}",
        (
            "- Product identity status counts: "
            f"{json.dumps(s.get('product_identity_status_counts', {}), sort_keys=True)}"
        ),
        f"- Targets with identity issues: {s.get('targets_with_identity_issues', 0)}",
        f"- Targets with zero usable LLC products: {s['targets_with_zero_usable_llc_products']}",
        f"- Targets with duplicate products: {s['targets_with_duplicate_products']}",
        (
            "- Targets with duplicate target+quarter products: "
            f"{s['targets_with_duplicate_target_quarters']}"
        ),
        f"- Targets with missing quarter metadata: {s['targets_with_missing_quarter_metadata']}",
        f"- Targets with unexpected products: {s['targets_with_unexpected_products']}",
        (
            "- Targets with malformed/inconsistent records: "
            f"{s['targets_with_malformed_or_inconsistent_records']}"
        ),
        "",
        "## Limitations",
        "",
    ]
    for lim in report.get("limitations", []):
        lines.append(f"- {lim}")
    lines += [
        "",
        "## Per-target (summary)",
        "",
        (
            "| KEPID | Status | LLC match | Distinct qtrs | "
            "Dup qtr | Missing qtr | Unexpected | ID issues | Rec issues |"
        ),
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["per_target"]:
        lines.append(
            "| "
            f"{r['kepid']} | {r['query_status']} | {r['n_llc_science_products']} | "
            f"{r['n_distinct_quarters']} | {len(r.get('duplicate_target_quarter_counts', []))} | "
            f"{r['missing_quarter_product_count']} | {r['unexpected_product_count']} | "
            f"{len(r.get('identity_issues', []))} | {len(r['record_issues'])} |"
        )
    lines.append("")
    return "\n".join(lines)