"""Pilot readiness diagnostics and reporting.

All unmeasured values must be reported as NOT MEASURED. No fabrication.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NOT_MEASURED = "NOT_MEASURED"


def _load(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def build_readiness_report(
    *,
    selection_manifest: Path | None = None,
    availability_manifest: Path | None = None,
    download_manifest: Path | None = None,
    processing_manifest: Path | None = None,
) -> dict[str, Any]:
    sel = _load(selection_manifest)
    avail = _load(availability_manifest)
    _load(download_manifest)
    _load(processing_manifest)

    targets = sel.get("targets", []) if sel else []
    availability_by_kepid = {}
    if avail:
        for r in avail.get("results", []):
            if "kepid" in r:
                availability_by_kepid[int(r["kepid"])] = r

    per_target = []
    for t in targets:
        kepid = int(t["kepid"])
        a = availability_by_kepid.get(kepid)
        if a:
            from astrotransit.pilot.product_identity import filter_identity_matching_products

            products = a.get("products", [])
            matching, _rejected = filter_identity_matching_products(
                kepid, products if isinstance(products, list) else [], source="diagnostics"
            )
            quarters = sorted(
                {
                    int(p.get("quarter"))
                    for p in matching
                    if p.get("quarter") is not None and str(p.get("quarter")) != ""
                }
            )
            n_available = len(matching)
            quarters_available = quarters
        else:
            n_available = NOT_MEASURED
            quarters_available = NOT_MEASURED
        per_target.append(
            {
                "kepid": kepid,
                "selection_status": "selected",
                "mast_availability_status": a.get("query_status") if a else NOT_MEASURED,
                "n_available_long_cadence_products": n_available,
                "quarters_available": quarters_available,
                "download_status": "not_downloaded",
                "integrity_status": NOT_MEASURED,
                "preprocessing_status": NOT_MEASURED,
                "valid_observation_counts": NOT_MEASURED,
                "n_segments": NOT_MEASURED,
                "usable_baseline": NOT_MEASURED,
                "bls_search_status": NOT_MEASURED,
                "n_independent_candidates": NOT_MEASURED,
                "matching_outcomes": NOT_MEASURED,
                "d001_label_eligibility": NOT_MEASURED,
                "exclusion_reasons": NOT_MEASURED,
            }
        )

    summary = {
        "unique_kepids_selected": len({int(t["kepid"]) for t in targets}) if targets else 0,
        "targets_with_available_products": (
            sum(
                1
                for r in per_target
                if isinstance(r["n_available_long_cadence_products"], int)
                and r["n_available_long_cadence_products"] > 0
            )
            if avail
            else NOT_MEASURED
        ),
        "product_counts": (
            sum(
                r["n_available_long_cadence_products"]
                for r in per_target
                if isinstance(r["n_available_long_cadence_products"], int)
            )
            if avail
            else NOT_MEASURED
        ),
        "quarter_coverage": NOT_MEASURED if not avail else "see_per_target",
        "targets_with_successfully_processed_light_curves": NOT_MEASURED,
        "candidate_yield": NOT_MEASURED,
        "matching_outcome_counts": NOT_MEASURED,
        "eligible_supervised_samples": NOT_MEASURED,
        "unique_kepids_per_supervised_class": NOT_MEASURED,
        "mixed_label_kepids": NOT_MEASURED,
        "missing_data_and_processing_failure_rates": NOT_MEASURED,
    }
    return {
        "report_type": "pilot_readiness",
        "manifests": {
            "selection_manifest": str(selection_manifest) if selection_manifest else None,
            "availability_manifest": str(availability_manifest) if availability_manifest else None,
            "download_manifest": str(download_manifest) if download_manifest else None,
            "processing_manifest": str(processing_manifest) if processing_manifest else None,
        },
        "approved_bls_config": {
            "period_min_days": 0.5,
            "duration_max_hours": 11.0,
            "status": "approved_initial_experimental_setting",
            "note": (
                "Narrows initial search duration coverage; not scientifically "
                "validated optimum."
            ),
        },
        "summary": summary,
        "per_target": per_target,
        "limitations": [
            "No downloads occurred in this milestone.",
            (
                "MAST availability, processing, BLS, matching, and dataset eligibility "
                "are NOT MEASURED unless backed by authorized/acquired local artifacts."
            ),
            "No CNN training performed.",
        ],
    }