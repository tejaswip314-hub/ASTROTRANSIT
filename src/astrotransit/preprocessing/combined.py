"""Combine independently preprocessed segments/quarters for unified D-008 BLS discovery.

Preserves timestamps, segment IDs, quarter IDs, source provenance, and gaps.
No interpolation across segment/quarter boundaries.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from astrotransit.preprocessing.models import PreprocessingResult


@dataclass
class CombinedPreprocessingResult:
    """Unified multi-segment/multi-quarter preprocessing result for one KEPID."""

    source_path: Path | None
    source_sha256: str | None
    kepid: int | None
    quarter_header: int | None
    config: Any
    time_bkjd: np.ndarray
    raw_flux: np.ndarray
    raw_flux_err: np.ndarray
    quality: np.ndarray
    quality_column: str
    cadenceno: np.ndarray | None
    quarter: np.ndarray
    segment_id: np.ndarray
    is_valid: np.ndarray
    exclusion_reason: np.ndarray
    normalized_flux: np.ndarray
    detrended_flux: np.ndarray
    combined_time_bkjd: np.ndarray
    combined_flux: np.ndarray
    combined_flux_err: np.ndarray
    combined_segment_id: np.ndarray
    combined_quality: np.ndarray
    combined_quarter: np.ndarray
    combined_cadenceno: np.ndarray | None
    segments: list[Any]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path) if self.source_path else None,
            "source_sha256": self.source_sha256,
            "kepid": self.kepid,
            "quarter_header": self.quarter_header,
            "quality_column": self.quality_column,
            "n_input": int(len(self.time_bkjd)),
            "n_retained": int(np.sum(self.is_valid)) if len(self.is_valid) else 0,
            "n_rejected": int(np.sum(~self.is_valid)) if len(self.is_valid) else 0,
            "n_segments": len(self.segments),
            "config": self.config.__dict__ if hasattr(self.config, "__dict__") else self.config,
            "segments": [s.__dict__ if hasattr(s, "__dict__") else s for s in self.segments],
            "summary": self.summary,
            "discovery_mode": "unified_d008",
            "source_fits_sha256s": self.summary.get("source_fits_sha256s", []),
        }


def combine_preprocessing_results(results: list[PreprocessingResult]) -> CombinedPreprocessingResult:  # noqa: E501
    if not results:
        raise ValueError("No preprocessing results to combine")
    # stable order by (kepid, quarter, source_sha256, source_path)
    results = sorted(
        results,
        key=lambda r: (
            int(r.kepid) if r.kepid is not None else -1,
            int(r.quarter_header) if r.quarter_header is not None else -1,
            str(r.source_sha256 or ""),
            str(r.source_path),
        ),
    )
    kepids = {int(r.kepid) for r in results if r.kepid is not None}
    if len(kepids) != 1:
        raise ValueError(f"Combined preprocessing requires single KEPID, got {sorted(kepids)}")
    kepid = next(iter(kepids))

    # Concatenate per-result combined arrays in time order.
    # Keep segment IDs globally unique.
    parts = []
    seg_offset = 0
    source_shas = []
    source_paths = []
    quarters = []
    source_identity_reports: list[dict[str, Any]] = []
    for r in results:
        src = str(r.source_sha256 or "")
        source_shas.append(src)
        source_paths.append(str(r.source_path))
        quarters.append(r.quarter_header)
        raw_ident = None
        if isinstance(getattr(r, "summary", None), dict):
            raw_ident = r.summary.get("target_identity_validation")
        ident = dict(raw_ident) if isinstance(raw_ident, dict) else {}
        source_identity_reports.append(
            {
                "source_path": str(getattr(r, "source_path", "")),
                "source_sha256": getattr(r, "source_sha256", None),
                "observed_kepid": ident.get("observed_kepid", getattr(r, "kepid", None)),
                "expected_kepid": ident.get("expected_kepid"),
                "validated": ident.get("validated", False),
                "status": ident.get("status", "not_validated"),
                "mode": ident.get("mode", "inspection_only"),
                # Preserve original evidence payload for audit/debug.
                "original_target_identity_validation": (
                    dict(raw_ident) if isinstance(raw_ident, dict) else None
                ),
            }
        )
        t = np.asarray(r.combined_time_bkjd, dtype=np.float64)
        f = np.asarray(r.combined_flux, dtype=np.float64)
        e = np.asarray(r.combined_flux_err, dtype=np.float64)
        sid = np.asarray(r.combined_segment_id, dtype=np.int64) + seg_offset
        q = np.asarray(r.combined_quarter, dtype=np.int64)
        qcol = np.asarray(r.combined_quality, dtype=np.int64) if getattr(r, "combined_quality", None) is not None else np.zeros(len(t), dtype=np.int64)  # noqa: E501
        cad = np.asarray(r.combined_cadenceno, dtype=np.int64) if r.combined_cadenceno is not None else None  # noqa: E501
        if len(t):
            parts.append((t, f, e, sid, q, qcol, cad, src))
        if len(r.segments):
            seg_offset += int(max(int(s.segment_id) for s in r.segments)) + 1
        else:
            seg_offset += 1

    if parts:
        # sort by time, then source, then original index for determinism
        all_rows = []
        for t, f, e, sid, q, qcol, cad, src in parts:
            for i in range(len(t)):
                all_rows.append((float(t[i]), src, i, f[i], e[i], int(sid[i]), int(q[i]), int(qcol[i]), int(cad[i]) if cad is not None else -1, cad is not None))  # noqa: E501
        all_rows.sort(key=lambda x: (x[0], x[1], x[2]))
        ct = np.array([r[0] for r in all_rows], dtype=np.float64)
        cf = np.array([r[3] for r in all_rows], dtype=np.float64)
        ce = np.array([r[4] for r in all_rows], dtype=np.float64)
        csid = np.array([r[5] for r in all_rows], dtype=np.int64)
        cq = np.array([r[6] for r in all_rows], dtype=np.int64)
        cqcol = np.array([r[7] for r in all_rows], dtype=np.int64)
        has_cad = any(r[9] for r in all_rows)
        ccad = np.array([r[8] for r in all_rows], dtype=np.int64) if has_cad else None
    else:
        ct = cf = ce = np.array([], dtype=np.float64)
        csid = cq = cqcol = np.array([], dtype=np.int64)
        ccad = None

    source_shas_sorted = sorted(set(source_shas))
    discovery_input_hash = hashlib.sha256(
        json.dumps(
            {"kepid": kepid, "source_fits_sha256s": source_shas_sorted, "n_points": int(len(ct))},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    summary = {
        "discovery_mode": "unified_d008",
        "kepid": kepid,
        "n_source_files": len(results),
        "source_fits_sha256s": source_shas_sorted,
        "source_paths": [str(p).replace("\\", "/") for p in source_paths],
        "quarters": [int(q) if q is not None else None for q in quarters],
        "n_combined_observations": int(len(ct)),
        "discovery_input_hash": discovery_input_hash,
        "source_identity_reports": source_identity_reports,
    }

    # For compatibility, provide empty/full-length original arrays (not used by unified BLS path).
    empty_f64 = np.array([], dtype=np.float64)
    empty_i64 = np.array([], dtype=np.int64)
    empty_b = np.array([], dtype=bool)
    empty_obj = np.array([], dtype=object)
    combined_source_sha = discovery_input_hash

    return CombinedPreprocessingResult(
        source_path=Path(source_paths[0]) if source_paths else None,
        source_sha256=combined_source_sha,
        kepid=kepid,
        quarter_header=None,
        config=results[0].config,
        time_bkjd=empty_f64,
        raw_flux=empty_f64,
        raw_flux_err=empty_f64,
        quality=empty_i64,
        quality_column=results[0].quality_column,
        cadenceno=None,
        quarter=empty_i64,
        segment_id=empty_i64,
        is_valid=empty_b,
        exclusion_reason=empty_obj,
        normalized_flux=empty_f64,
        detrended_flux=empty_f64,
        combined_time_bkjd=ct,
        combined_flux=cf,
        combined_flux_err=ce,
        combined_segment_id=csid,
        combined_quality=cqcol,
        combined_quarter=cq,
        combined_cadenceno=ccad,
        segments=[],
        summary=summary,
    )
