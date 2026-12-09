"""Deterministic AstroNet global/local view adapter.

Implements the original AstroNet view-generation semantics pinned in:
- docs/decisions/ASTRONET_VIEW_ADAPTER_SPEC_V1.md
- config/astronet_view_adapter.yaml

Source reference (immutable):
  https://github.com/google-research/exoplanet-ml
  commit 134f3875e1b2b3df6165bdaaac24f9e7cea344a4
  files:
    - exoplanet-ml/astronet/data/preprocess.py
    - exoplanet-ml/light_curve/binning.py
    - exoplanet-ml/light_curve/util.py
    - exoplanet-ml/astronet/data/generate_input_records.py

This module is isolated. It does not modify or call existing preprocessing,
BLS, matching, dataset extraction, or production pipeline code.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from astrotransit.adapter.models import AdapterFailure, AdapterResult, ViewDiagnostics

ADAPTER_SPEC_VERSION = "astronet_view_adapter.v1-proposed"
SOURCE_REFERENCE_COMMIT_SHA = "134f3875e1b2b3df6165bdaaac24f9e7cea344a4"
SOURCE_REFERENCE_REPOSITORY = "https://github.com/google-research/exoplanet-ml"

# Original AstroNet constants (pinned).
GLOBAL_NUM_BINS = 2001
GLOBAL_BIN_WIDTH_FACTOR = 1.0 / 2001.0
LOCAL_NUM_BINS = 201
LOCAL_BIN_WIDTH_FACTOR = 0.16
LOCAL_NUM_DURATIONS = 4


class AdapterError(ValueError):
    """Raised for fail-closed adapter validation/construction errors."""

    def __init__(self, code: str, message: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.diagnostics = diagnostics or {}


@dataclass(frozen=True)
class AdapterConfig:
    """Explicit adapter configuration.

    Original AstroNet constants are fixed by default. ASTROTRANSIT-specific
    thresholds are UNVALIDATED and None means "record only / no arbitrary cutoff".
    """

    spec_version: str = ADAPTER_SPEC_VERSION
    source_reference_commit_sha: str = SOURCE_REFERENCE_COMMIT_SHA
    global_num_bins: int = GLOBAL_NUM_BINS
    global_bin_width_factor: float = GLOBAL_BIN_WIDTH_FACTOR
    local_num_bins: int = LOCAL_NUM_BINS
    local_bin_width_factor: float = LOCAL_BIN_WIDTH_FACTOR
    local_num_durations: float = LOCAL_NUM_DURATIONS
    aggregation: str = "median"
    empty_bin_fallback: str = "median_of_full_input_values"
    normalize: bool = True
    stable_sort: bool = True
    # UNVALIDATED thresholds (None = record-only; do not apply arbitrary cutoffs).
    min_finite_observations: int | None = None
    min_global_nonempty_bin_fraction: float | None = None
    min_local_nonempty_bin_fraction: float | None = None
    min_local_transit_bin_coverage: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and bool(np.isfinite(value))


def _sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(contiguous.view(np.uint8).tobytes())
    return h.hexdigest()


def phase_fold_time(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Phase-fold time values using the original AstroNet formula.

    Original source: light_curve/util.py::phase_fold_time
    result = mod(time + (period/2 - t0), period) - period/2
    """
    time = np.asarray(time, dtype=np.float64)
    if not _is_finite_number(period) or float(period) <= 0:
        raise AdapterError("invalid_period", f"period must be finite and > 0, got {period!r}")
    if not _is_finite_number(t0):
        raise AdapterError("invalid_epoch", f"epoch/t0 must be finite, got {t0!r}")
    half_period = float(period) / 2.0
    result = np.mod(time + (half_period - float(t0)), float(period))
    result -= half_period
    return result


def phase_fold_and_sort_light_curve(
    time: np.ndarray,
    values: np.ndarray,
    period: float,
    t0: float,
    *,
    stable: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phase fold and sort by ascending folded time.

    Original source: astronet/data/preprocess.py::phase_fold_and_sort_light_curve
    Determinism note: original used np.argsort default; this adapter defaults to
    stable sort as an explicit deterministic implementation choice.
    """
    folded = phase_fold_time(time, period, t0)
    values = np.asarray(values)
    if len(values) != len(folded):
        raise AdapterError(
            "length_mismatch",
            f"time/values length mismatch: {len(folded)} != {len(values)}",
            {"n_time": int(len(folded)), "n_values": int(len(values))},
        )
    kind = "mergesort" if stable else "quicksort"
    sorted_i = np.argsort(folded, kind=kind)
    return folded[sorted_i], values[sorted_i], sorted_i


def bin_and_aggregate(
    x: np.ndarray,
    y: np.ndarray,
    num_bins: int,
    bin_width: float,
    x_min: float,
    x_max: float,
    aggr_fn: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate y-values in uniform intervals along x using sliding bins.

    Original source: light_curve/binning.py::bin_and_aggregate
    x must be sorted in ascending order.
    """
    if aggr_fn is None:
        aggr_fn = np.median

    if not isinstance(num_bins, (int, np.integer)) or int(num_bins) < 2:
        raise AdapterError("invalid_num_bins", f"num_bins must be >= 2, got {num_bins!r}")
    num_bins = int(num_bins)

    x = np.asarray(x)
    y = np.asarray(y)
    x_len = len(x)
    if x_len < 2:
        raise AdapterError("insufficient_observations", f"len(x) must be >= 2, got {x_len}")
    if x_len != len(y):
        raise AdapterError(
            "length_mismatch",
            f"len(x) ({x_len}) must equal len(y) ({len(y)})",
            {"n_x": int(x_len), "n_y": int(len(y))},
        )

    if not _is_finite_number(x_min) or not _is_finite_number(x_max):
        raise AdapterError("invalid_bin_range", "x_min/x_max must be finite")
    x_min = float(x_min)
    x_max = float(x_max)
    if x_min >= x_max:
        raise AdapterError("invalid_bin_range", f"x_min ({x_min}) must be < x_max ({x_max})")
    if x_min > float(x[-1]):
        raise AdapterError(
            "invalid_bin_range",
            f"x_min ({x_min}) must be <= largest x value ({float(x[-1])})",
        )

    if not _is_finite_number(bin_width):
        raise AdapterError("invalid_bin_width", f"bin_width must be finite, got {bin_width!r}")
    bin_width = float(bin_width)
    if bin_width <= 0:
        raise AdapterError("invalid_bin_width", f"bin_width must be positive, got {bin_width}")
    if bin_width >= (x_max - x_min):
        raise AdapterError(
            "invalid_bin_width",
            f"bin_width ({bin_width}) must be < x_max-x_min ({x_max - x_min})",
        )

    bin_spacing = (x_max - x_min - bin_width) / (num_bins - 1)

    default_dtype = y.dtype if isinstance(y.dtype, np.floating) else np.float64
    default_value = np.zeros_like(y[0], dtype=default_dtype)
    result = np.repeat([default_value], num_bins, axis=0)
    bin_counts = np.zeros(num_bins, dtype=np.int32)

    # Find the first element of x >= x_min.
    x_start = 0
    while x_start < x_len and x[x_start] < x_min:
        x_start += 1
    if x_start >= x_len:
        return result, bin_counts

    bin_min = x_min
    bin_max = x_min + bin_width
    j_start = x_start
    j_end = x_start

    for i in range(num_bins):
        while j_start < x_len and x[j_start] < bin_min:
            j_start += 1
        while j_end < x_len and x[j_end] < bin_max:
            j_end += 1

        if j_end > j_start:
            result[i] = aggr_fn(y[j_start:j_end], axis=0)
            bin_counts[i] = j_end - j_start

        bin_min += bin_spacing
        bin_max += bin_spacing

    return result, bin_counts


def _normalize_view(view: np.ndarray, *, view_name: str) -> tuple[np.ndarray, dict[str, float]]:
    centered_median = float(np.median(view, axis=0))
    centered = view - np.median(view, axis=0)
    min_after_center = float(np.min(centered, axis=0))
    denominator = float(np.abs(np.min(centered, axis=0)))
    if not np.isfinite(denominator) or denominator == 0.0:
        raise AdapterError(
            "invalid_normalization_denominator",
            f"{view_name} normalization denominator is zero/non-finite: {denominator}",
            {"view_name": view_name, "denominator": denominator},
        )
    normalized = centered / denominator
    return normalized, {
        "median_view_before_center": centered_median,
        "min_view_after_center": min_after_center,
        "normalization_denominator": denominator,
    }


def generate_view(
    time: np.ndarray,
    values: np.ndarray,
    *,
    num_bins: int,
    bin_width: float,
    t_min: float,
    t_max: float,
    normalize: bool = True,
    view_name: str = "view",
) -> tuple[np.ndarray, np.ndarray, ViewDiagnostics]:
    """Generate a phase-folded, binned, normalized AstroNet view.

    Original source: astronet/data/preprocess.py::generate_view
    """
    x = np.asarray(time, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    view, bin_counts = bin_and_aggregate(x, y, num_bins, bin_width, t_min, t_max, aggr_fn=np.median)

    # Empty bins fall back to global median of the full input values array.
    fallback = float(np.median(y))
    if not np.isfinite(fallback):
        raise AdapterError(
            "invalid_input_values",
            f"{view_name} input median is non-finite; cannot apply empty-bin fallback",
            {"view_name": view_name},
        )
    view = np.where(bin_counts > 0, view, fallback).astype(np.float64)

    if normalize:
        view, norm = _normalize_view(view, view_name=view_name)
    else:
        norm = {
            "median_view_before_center": float(np.median(view, axis=0)),
            "min_view_after_center": float(np.min(view - np.median(view, axis=0))),
            "normalization_denominator": float("nan"),
        }

    diagnostics = ViewDiagnostics(
        view_name=view_name,
        num_bins=int(num_bins),
        bin_width=float(bin_width),
        t_min=float(t_min),
        t_max=float(t_max),
        n_input_points=int(len(y)),
        n_empty_bins=int(np.sum(bin_counts == 0)),
        n_nonempty_bins=int(np.sum(bin_counts > 0)),
        empty_bin_fraction=float(np.mean(bin_counts == 0)),
        nonempty_bin_fraction=float(np.mean(bin_counts > 0)),
        min_bin_count=int(np.min(bin_counts)),
        max_bin_count=int(np.max(bin_counts)),
        median_input_values=fallback,
        median_view_before_center=norm["median_view_before_center"],
        min_view_after_center=norm["min_view_after_center"],
        normalization_denominator=norm["normalization_denominator"],
    )
    return view.astype(np.float32), bin_counts.astype(np.int32), diagnostics


def global_view(
    time: np.ndarray,
    values: np.ndarray,
    period: float,
    *,
    num_bins: int = GLOBAL_NUM_BINS,
    bin_width_factor: float = GLOBAL_BIN_WIDTH_FACTOR,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, ViewDiagnostics]:
    """Original AstroNet global view."""
    if not _is_finite_number(period) or float(period) <= 0:
        raise AdapterError("invalid_period", f"period must be finite and > 0, got {period!r}")
    return generate_view(
        time,
        values,
        num_bins=num_bins,
        bin_width=float(period) * float(bin_width_factor),
        t_min=-float(period) / 2.0,
        t_max=float(period) / 2.0,
        normalize=normalize,
        view_name="global_view",
    )


def local_view(
    time: np.ndarray,
    values: np.ndarray,
    period: float,
    duration_days: float,
    *,
    num_bins: int = LOCAL_NUM_BINS,
    bin_width_factor: float = LOCAL_BIN_WIDTH_FACTOR,
    num_durations: float = LOCAL_NUM_DURATIONS,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray, ViewDiagnostics]:
    """Original AstroNet local view."""
    if not _is_finite_number(period) or float(period) <= 0:
        raise AdapterError("invalid_period", f"period must be finite and > 0, got {period!r}")
    if not _is_finite_number(duration_days) or float(duration_days) <= 0:
        raise AdapterError(
            "invalid_duration",
            f"duration_days must be finite and > 0, got {duration_days!r}",
        )
    return generate_view(
        time,
        values,
        num_bins=num_bins,
        bin_width=float(duration_days) * float(bin_width_factor),
        t_min=max(-float(period) / 2.0, -float(duration_days) * float(num_durations)),
        t_max=min(float(period) / 2.0, float(duration_days) * float(num_durations)),
        normalize=normalize,
        view_name="local_view",
    )


def _validate_identity(candidate_id: Any, kepid: Any) -> tuple[str, int]:
    if candidate_id is None or (isinstance(candidate_id, str) and not candidate_id.strip()):
        raise AdapterError("invalid_identity", "candidate_id is required")
    if not isinstance(candidate_id, str):
        candidate_id = str(candidate_id)

    if kepid is None or isinstance(kepid, bool) or not isinstance(kepid, (int, np.integer)):
        # allow integer-like strings/numpy ints but be strict about bool
        if isinstance(kepid, str) and kepid.strip().isdigit():
            kepid_int = int(kepid.strip())
        else:
            raise AdapterError("invalid_identity", f"kepid must be an integer, got {kepid!r}")
    else:
        kepid_int = int(kepid)
    if kepid_int <= 0:
        raise AdapterError("invalid_identity", f"kepid must be positive, got {kepid_int!r}")
    return candidate_id, kepid_int


def _coerce_provenance(provenance: dict[str, Any] | None) -> dict[str, Any]:
    prov = dict(provenance or {})
    # Only keep JSON-safe scalar/array-hash metadata; caller controls content.
    return prov


def _failure(
    *,
    candidate_id: Any,
    kepid: Any,
    code: str,
    reason: str,
    diagnostics: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    config: AdapterConfig | None = None,
) -> AdapterFailure:
    cfg = config or AdapterConfig()
    cid = None if candidate_id is None else str(candidate_id)
    kid = None
    if isinstance(kepid, (int, np.integer)) and not isinstance(kepid, bool):
        kid = int(kepid)
    elif isinstance(kepid, str) and kepid.strip().isdigit():
        kid = int(kepid.strip())
    prov = _coerce_provenance(provenance)
    prov.setdefault("adapter_spec_version", cfg.spec_version)
    prov.setdefault("source_reference_commit_sha", cfg.source_reference_commit_sha)
    prov.setdefault("config_hash", cfg.config_hash())
    return AdapterFailure(
        status="failed",
        candidate_id=cid,
        kepid=kid,
        reason=reason,
        error_code=code,
        diagnostics=diagnostics or {},
        provenance=prov,
    )


def build_astronet_views(
    *,
    combined_time_bkjd: np.ndarray,
    combined_flux: np.ndarray,
    period_days: float,
    epoch_bkjd: float,
    duration_hours: float,
    candidate_id: str,
    kepid: int,
    provenance: dict[str, Any] | None = None,
    config: AdapterConfig | None = None,
) -> AdapterResult | AdapterFailure:
    """Build AstroNet global/local views from validated ASTROTRANSIT inputs.

    This is the main isolated adapter entry point. It is fail-closed: invalid
    inputs produce a structured AdapterFailure with no tensors.
    """
    cfg = config or AdapterConfig()
    prov = _coerce_provenance(provenance)

    try:
        cid, kid = _validate_identity(candidate_id, kepid)

        if not _is_finite_number(period_days) or float(period_days) <= 0:
            raise AdapterError(
                "invalid_period",
                f"period_days must be finite and > 0, got {period_days!r}",
            )
        if not _is_finite_number(epoch_bkjd):
            raise AdapterError("invalid_epoch", f"epoch_bkjd must be finite, got {epoch_bkjd!r}")
        if not _is_finite_number(duration_hours) or float(duration_hours) <= 0:
            raise AdapterError(
                "invalid_duration",
                f"duration_hours must be finite and > 0, got {duration_hours!r}",
            )

        period = float(period_days)
        epoch = float(epoch_bkjd)
        duration_days = float(duration_hours) / 24.0
        if not np.isfinite(duration_days) or duration_days <= 0:
            raise AdapterError(
                "invalid_duration",
                f"duration_days must be finite and > 0 after conversion, got {duration_days!r}",
            )
        if duration_days >= period:
            raise AdapterError(
                "invalid_duration",
                f"duration_days ({duration_days}) must be < period_days ({period})",
                {"duration_days": duration_days, "period_days": period},
            )

        time = np.asarray(combined_time_bkjd, dtype=np.float64)
        flux = np.asarray(combined_flux, dtype=np.float64)
        if time.ndim != 1 or flux.ndim != 1:
            raise AdapterError(
                "invalid_input_shape",
                f"time/flux must be 1D arrays, got {time.shape} and {flux.shape}",
            )
        if len(time) != len(flux):
            raise AdapterError(
                "length_mismatch",
                f"combined_time_bkjd/combined_flux length mismatch: {len(time)} != {len(flux)}",
                {"n_time": int(len(time)), "n_flux": int(len(flux))},
            )
        if len(time) < 2:
            raise AdapterError(
                "insufficient_observations",
                f"at least 2 observations required, got {len(time)}",
                {"n_observations": int(len(time))},
            )
        if not np.all(np.isfinite(time)):
            raise AdapterError(
                "nonfinite_input",
                "combined_time_bkjd contains non-finite values",
                {"n_nonfinite_time": int(np.size(time) - np.count_nonzero(np.isfinite(time)))},
            )
        if not np.all(np.isfinite(flux)):
            raise AdapterError(
                "nonfinite_input",
                "combined_flux contains non-finite values",
                {"n_nonfinite_flux": int(np.size(flux) - np.count_nonzero(np.isfinite(flux)))},
            )

        # Record-only UNVALIDATED threshold (no arbitrary cutoff when None).
        if cfg.min_finite_observations is not None and len(time) < int(
            cfg.min_finite_observations
        ):
            raise AdapterError(
                "insufficient_observations",
                (
                    f"n_observations {len(time)} < configured min_finite_observations "
                    f"{int(cfg.min_finite_observations)}"
                ),
                {
                    "n_observations": int(len(time)),
                    "min_finite_observations": int(cfg.min_finite_observations),
                },
            )

        folded_time, folded_flux, sorted_idx = phase_fold_and_sort_light_curve(
            time,
            flux,
            period,
            epoch,
            stable=cfg.stable_sort,
        )

        gv, _gv_counts, gv_diag = global_view(
            folded_time,
            folded_flux,
            period,
            num_bins=cfg.global_num_bins,
            bin_width_factor=cfg.global_bin_width_factor,
            normalize=cfg.normalize,
        )
        lv, _lv_counts, lv_diag = local_view(
            folded_time,
            folded_flux,
            period,
            duration_days,
            num_bins=cfg.local_num_bins,
            bin_width_factor=cfg.local_bin_width_factor,
            num_durations=cfg.local_num_durations,
            normalize=cfg.normalize,
        )

        gv = np.asarray(gv, dtype=np.float32).reshape(cfg.global_num_bins, 1)
        lv = np.asarray(lv, dtype=np.float32).reshape(cfg.local_num_bins, 1)

        # Hard output checks.
        if gv.shape != (cfg.global_num_bins, 1) or lv.shape != (cfg.local_num_bins, 1):
            raise AdapterError(
                "invalid_output_shape",
                f"unexpected output shapes: global={gv.shape}, local={lv.shape}",
            )
        if gv.dtype != np.float32 or lv.dtype != np.float32:
            raise AdapterError(
                "invalid_output_dtype",
                f"unexpected output dtypes: global={gv.dtype}, local={lv.dtype}",
            )
        if not np.all(np.isfinite(gv)) or not np.all(np.isfinite(lv)):
            raise AdapterError("nonfinite_output", "output views contain non-finite values")

        prov_out: dict[str, Any] = {
            "adapter_spec_version": cfg.spec_version,
            "source_reference_commit_sha": cfg.source_reference_commit_sha,
            "config_hash": cfg.config_hash(),
            "candidate_id": cid,
            "kepid": kid,
            "period_days": period,
            "epoch_bkjd": epoch,
            "duration_hours": float(duration_hours),
            "duration_days": duration_days,
            "n_input_observations": int(len(time)),
            "n_finite_observations_used": int(len(time)),
            "sort_policy": "stable_mergesort" if cfg.stable_sort else "quicksort",
            "input_time_sha256": _sha256_array(time),
            "input_flux_sha256": _sha256_array(flux),
            "folded_time_sha256": _sha256_array(np.asarray(folded_time, dtype=np.float64)),
            "folded_flux_sha256": _sha256_array(np.asarray(folded_flux, dtype=np.float64)),
            "sort_index_sha256": _sha256_array(np.asarray(sorted_idx, dtype=np.int64)),
            "output_global_sha256": _sha256_array(gv),
            "output_local_sha256": _sha256_array(lv),
        }
        # Include caller-provided provenance (identity/checksums etc.) without
        # overriding computed fields.
        for k, v in prov.items():
            prov_out.setdefault(k, v)

        return AdapterResult(
            status="ok",
            candidate_id=cid,
            kepid=kid,
            global_view=gv,
            local_view=lv,
            global_diagnostics=gv_diag,
            local_diagnostics=lv_diag,
            provenance=prov_out,
        )

    except AdapterError as exc:
        diagnostics = dict(exc.diagnostics)
        diagnostics.setdefault("n_input_observations", _safe_len(combined_time_bkjd))
        diagnostics.setdefault("n_input_flux", _safe_len(combined_flux))
        if _is_finite_number(duration_hours):
            diagnostics.setdefault("duration_days", float(duration_hours) / 24.0)
        return _failure(
            candidate_id=candidate_id,
            kepid=kepid,
            code=exc.code,
            reason=exc.message,
            diagnostics=diagnostics,
            provenance=prov,
            config=cfg,
        )
    except Exception as exc:  # noqa: BLE001 - fail closed with structured record
        return _failure(
            candidate_id=candidate_id,
            kepid=kepid,
            code="unexpected_error",
            reason=f"unexpected adapter error: {type(exc).__name__}: {exc}",
            diagnostics={"n_input_observations": _safe_len(combined_time_bkjd)},
            provenance=prov,
            config=cfg,
        )


def _safe_len(value: Any) -> int | None:
    try:
        return int(len(value))
    except Exception:
        return None
