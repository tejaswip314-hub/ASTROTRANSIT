"""Independent BLS transit discovery (D-002/D-003/D-012).

Searches preprocessed light curves for periodic transit-like dips. No KOI catalogue
ephemerides or labels are used in discovery.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from astropy.timeseries import BoxLeastSquares

from astrotransit.search.config import load_search_config, validate_search_config
from astrotransit.search.models import BLSCandidate, BLSSearchConfig, BLSSearchResult


class BLSSearchError(ValueError):
    """Raised when BLS search cannot be performed."""


def _validate_config(config: BLSSearchConfig) -> None:
    try:
        validate_search_config(config)
    except ValueError as exc:
        raise BLSSearchError(str(exc)) from exc


def _duration_grid(config: BLSSearchConfig) -> np.ndarray:
    return (
        np.linspace(config.duration_min_hours, config.duration_max_hours, config.n_durations)
        / 24.0
    )


def _usable_baseline(time: np.ndarray) -> float:
    if len(time) < 2:
        return 0.0
    return float(np.max(time) - np.min(time))


def _count_observed_transits(
    time: np.ndarray, period: float, t0: float, duration: float
) -> tuple[int, int]:
    if period <= 0:
        return 0, 0
    # transit centers for epochs overlapping observed range
    tmin, tmax = float(np.min(time)), float(np.max(time))
    k_min = int(np.floor((tmin - t0) / period)) - 1
    k_max = int(np.ceil((tmax - t0) / period)) + 1
    n_transits = 0
    n_points = 0
    half = duration / 2.0
    for k in range(k_min, k_max + 1):
        tc = t0 + k * period
        in_transit = np.abs(time - tc) <= half
        count = int(np.sum(in_transit))
        if count > 0:
            n_transits += 1
            n_points += count
    return n_transits, n_points


def _pick_peaks(
    periods: np.ndarray,
    power: np.ndarray,
    durations: np.ndarray,
    transit_times: np.ndarray,
    depths: np.ndarray,
    config: BLSSearchConfig,
) -> list[int]:
    order = np.argsort(power)[::-1]
    selected: list[int] = []
    for idx in order:
        if len(selected) >= config.top_n_peaks:
            break
        p = float(periods[idx])
        if not np.isfinite(p) or p <= 0:
            continue
        too_close = False
        for s in selected:
            ps = float(periods[s])
            sep = abs(p - ps) / max(ps, 1e-12)
            if sep < config.peak_min_separation_factor:
                too_close = True
                break
        if too_close:
            continue
        selected.append(int(idx))
    return selected


def _safe_float(value: Any) -> float | None:
    """Convert scalar-like values to finite float; return None for tuples/invalid values."""
    if isinstance(value, (tuple, list, np.ndarray)):
        return None
    try:
        v = float(value)
    except Exception:
        return None
    return v if np.isfinite(v) else None


def _stat_value_err(value: Any) -> tuple[float | None, float | None]:
    """Extract (value, err) from astropy compute_stats tuple/scalar outputs."""
    if isinstance(value, (tuple, list, np.ndarray)):
        seq = list(value)
        if not seq:
            return None, None
        val = _safe_float(seq[0])
        err = _safe_float(seq[1]) if len(seq) > 1 else None
        return val, err
    return _safe_float(value), None


def _robust_transit_snr(
    time: np.ndarray, flux: np.ndarray, period: float, t0: float, duration: float
) -> float | None:
    """Point-estimate transit SNR: median depth / (OOT std / sqrt(n_in)).

    This is a simple diagnostic metric, not a calibrated detection statistic.
    """
    if period <= 0 or duration <= 0:
        return None
    in_t = np.abs(((time - t0 + 0.5 * period) % period) - 0.5 * period) < (duration / 2.0)
    oot = ~in_t
    n_in = int(np.sum(in_t))
    n_oot = int(np.sum(oot))
    if n_in < 1 or n_oot < 2:
        return None
    depth = float(np.median(flux[oot]) - np.median(flux[in_t]))
    oot_std = float(np.std(flux[oot], ddof=1))
    if not np.isfinite(oot_std) or oot_std <= 0:
        return None
    snr = depth / (oot_std / np.sqrt(n_in))
    return float(snr) if np.isfinite(snr) else None


def search_bls(
    time_bkjd: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray | None = None,
    *,
    config: BLSSearchConfig | str | Path | None = None,
    target_id: str | int | None = None,
    source_path: Path | None = None,
    source_sha256: str | None = None,
    preprocessing_provenance: dict[str, Any] | None = None,
) -> BLSSearchResult:
    """Run independent BLS discovery on preprocessed time/flux arrays.

    No KOI ephemerides or catalogue labels are used.
    """
    cfg = config if isinstance(config, BLSSearchConfig) else load_search_config(config or "search")
    _validate_config(cfg)

    t = np.asarray(time_bkjd, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    finite = np.isfinite(t) & np.isfinite(y)
    if flux_err is not None:
        dy_arr = np.asarray(flux_err, dtype=np.float64)
        finite &= np.isfinite(dy_arr) & (dy_arr > 0)
    else:
        dy_arr = None

    t = t[finite]
    y = y[finite]
    dy = dy_arr[finite] if dy_arr is not None else None

    warnings: list[str] = []
    limitations: list[str] = [
        "BLS peak is a transit-candidate signal, not a confirmed planet.",
        "No KOI catalogue ephemerides or labels were used in discovery.",
        "Detection thresholds are not scientifically optimized unless experimentally validated.",
    ]
    baseline = _usable_baseline(t)
    n_obs = len(t)

    empty = BLSSearchResult(
        source_path=source_path,
        source_sha256=source_sha256,
        target_id=target_id,
        config=cfg,
        preprocessing_provenance=preprocessing_provenance or {},
        usable_baseline_days=baseline,
        n_observations=n_obs,
        periods_evaluated=0,
        durations_evaluated=0,
        period_grid_min_days=None,
        period_grid_max_days=None,
        candidates=[],
        periodogram=None,
        warnings=warnings,
        limitations=limitations,
    )

    if n_obs < cfg.min_observations:
        warnings.append(f"insufficient_observations: {n_obs} < {cfg.min_observations}")
        return empty
    if baseline < cfg.period_min_days * cfg.min_baseline_fraction:
        warnings.append(
            "insufficient_baseline: "
            f"{baseline:.4f}d < {cfg.period_min_days * cfg.min_baseline_fraction:.4f}d"
        )
        return empty

    effective_max = min(cfg.period_max_days, baseline / max(cfg.min_n_transits, 1))
    if effective_max < cfg.period_min_days:
        warnings.append(
            f"effective_max_period_below_min: {effective_max:.4f} < {cfg.period_min_days:.4f}"
        )
        return empty

    durations = _duration_grid(cfg)
    # Guard against durations longer than period/3 during search? BLS handles, but warn.
    model = BoxLeastSquares(t, y, dy=dy)
    try:
        periods = model.autoperiod(
            durations,
            minimum_period=cfg.period_min_days,
            maximum_period=effective_max,
            minimum_n_transit=cfg.min_n_transits,
            frequency_factor=cfg.frequency_factor,
        )
    except Exception as exc:
        raise BLSSearchError(f"failed to generate BLS period grid: {exc}") from exc

    periods = np.asarray(periods, dtype=np.float64)
    periods = periods[np.isfinite(periods) & (periods > 0)]
    if len(periods) == 0:
        warnings.append("empty_period_grid")
        return empty
    if len(periods) > cfg.max_periods:
        warnings.append(f"period_grid_truncated: {len(periods)} > {cfg.max_periods}")
        periods = np.linspace(float(periods.min()), float(periods.max()), cfg.max_periods)

    try:
        power_res = model.power(periods, durations, objective=cfg.objective)
    except Exception as exc:
        raise BLSSearchError(f"BLS power computation failed: {exc}") from exc

    p_arr = np.asarray(power_res.period, dtype=np.float64)
    pow_arr = np.asarray(power_res.power, dtype=np.float64)
    dur_arr = np.asarray(power_res.duration, dtype=np.float64)
    tt_arr = np.asarray(power_res.transit_time, dtype=np.float64)
    depth_arr = np.asarray(power_res.depth, dtype=np.float64)
    snr_arr = np.asarray(
        getattr(power_res, "depth_snr", np.full_like(pow_arr, np.nan)), dtype=np.float64
    )

    peak_indices = _pick_peaks(p_arr, pow_arr, dur_arr, tt_arr, depth_arr, cfg)
    candidates: list[BLSCandidate] = []

    for rank, idx in enumerate(peak_indices, start=1):
        period = float(p_arr[idx])
        duration = float(dur_arr[idx])
        t0 = float(tt_arr[idx])
        power = float(pow_arr[idx])
        depth = float(depth_arr[idx]) if np.isfinite(depth_arr[idx]) else float("nan")
        n_transits, n_points = _count_observed_transits(t, period, t0, duration)

        astropy_depth_snr = float(snr_arr[idx]) if np.isfinite(snr_arr[idx]) else float("nan")
        transit_snr = _robust_transit_snr(t, y, period, t0, duration)
        stats: dict[str, Any] = {
            "rank": rank,
            "period_days": period,
            "duration_hours": duration * 24.0,
            "epoch_bkjd": t0,
            "power": power,
            "depth": depth,
            "astropy_depth_snr": _safe_float(astropy_depth_snr),
            "transit_snr": _safe_float(transit_snr),
            "snr_definition": (
                "snr=astropy BoxLeastSquares depth_snr (depth/depth_err); "
                "transit_snr=median(in-oot depth)/(oot_std/sqrt(n_in)), diagnostic only"
            ),
            "log_likelihood": _safe_float(
                getattr(power_res, "log_likelihood", np.full_like(pow_arr, np.nan))[idx]
            ),
        }
        v_shape_metric: float | None = None
        try:
            cs = model.compute_stats(period, duration, t0)
            per_transit_count = np.asarray(cs.get("per_transit_count", []), dtype=float)
            observed = int(np.sum(per_transit_count > 0)) if len(per_transit_count) else n_transits
            n_transits = observed
            depth_phased, depth_phased_err = _stat_value_err(cs.get("depth_phased"))
            depth_half, depth_half_err = _stat_value_err(cs.get("depth_half"))
            depth_odd, depth_odd_err = _stat_value_err(cs.get("depth_odd"))
            depth_even, depth_even_err = _stat_value_err(cs.get("depth_even"))
            depth_stats, depth_stats_err = _stat_value_err(cs.get("depth"))
            stats.update(
                {
                    "per_transit_count": [int(x) for x in per_transit_count.tolist()],
                    "depth_stats": depth_stats,
                    "depth_stats_err": depth_stats_err,
                    "depth_phased": depth_phased,
                    "depth_phased_err": depth_phased_err,
                    "depth_half": depth_half,
                    "depth_half_err": depth_half_err,
                    "depth_odd": depth_odd,
                    "depth_odd_err": depth_odd_err,
                    "depth_even": depth_even,
                    "depth_even_err": depth_even_err,
                    "harmonic_amplitude": _safe_float(cs.get("harmonic_amplitude")),
                    "harmonic_delta_log_likelihood": _safe_float(
                        cs.get("harmonic_delta_log_likelihood")
                    ),
                }
            )
            # Experimental diagnostic only: ratio of half-period depth to full-period depth.
            # Not a validated astrophysical v-shape metric.
            if depth_half is not None and np.isfinite(depth) and abs(depth) > 1e-12:
                v_shape_metric = float(depth_half / depth)
                stats["v_shape_metric_definition"] = (
                    "experimental diagnostic: depth_half/depth from astropy compute_stats; "
                    "not a validated v-shape metric"
                )
        except Exception as exc:
            warnings.append(f"compute_stats_failed_rank_{rank}: {exc}")

        quality_flags: list[str] = []
        ambiguity_flags: list[str] = []
        if n_transits < cfg.min_n_transits:
            quality_flags.append("insufficient_observed_transits")
        if not np.isfinite(depth) or depth <= 0:
            quality_flags.append("non_positive_depth")
        if not np.isfinite(astropy_depth_snr):
            quality_flags.append("astropy_depth_snr_unavailable")
        if cfg.power_threshold is not None and power < cfg.power_threshold:
            quality_flags.append("below_power_threshold")
        if (
            cfg.snr_threshold is not None
            and np.isfinite(astropy_depth_snr)
            and astropy_depth_snr < cfg.snr_threshold
        ):
            quality_flags.append("below_snr_threshold")
        if duration * 24 < cfg.duration_min_hours or duration * 24 > cfg.duration_max_hours:
            ambiguity_flags.append("duration_at_grid_edge")
        if period <= cfg.period_min_days * 1.01 or period >= effective_max * 0.99:
            ambiguity_flags.append("period_near_search_edge")
        # simple alias flags
        if rank == 1:
            pass
        for prev in candidates:
            ratio = period / prev.period_days if prev.period_days else np.nan
            for name, target in [("2x", 2.0), ("0.5x", 0.5), ("3x", 3.0), ("1/3x", 1 / 3)]:
                if np.isfinite(ratio) and abs(ratio - target) / target < 0.02:
                    ambiguity_flags.append(
                        f"possible_alias_{name}_of_rank_{prev.statistics.get('rank')}"
                    )

        target_str = (
            f"kep{int(target_id):09d}" if isinstance(target_id, (int, np.integer)) or (isinstance(target_id, str) and str(target_id).isdigit())  # noqa: E501
            else str(target_id or "target")
        )
        sig_payload = {
            "target_id": target_id,
            "rank": rank,
            "period_days": round(period, 12),
            "epoch_bkjd": round(t0, 12),
            "duration_hours": round(duration * 24.0, 12),
            "search_config": asdict(cfg),
            "source_sha256": source_sha256,
        }
        candidate_signature = hashlib.sha256(
            json.dumps(sig_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")  # noqa: E501
        ).hexdigest()
        cand = BLSCandidate(
            candidate_id=f"{target_str}-bls-{rank:04d}-{candidate_signature[:12]}",
            target_id=target_id,
            period_days=period,
            epoch_bkjd=t0,
            duration_hours=duration * 24.0,
            power=power,
            depth=depth,
            snr=_safe_float(astropy_depth_snr),
            astropy_depth_snr=_safe_float(astropy_depth_snr),
            transit_snr=_safe_float(transit_snr),
            n_transits_observed=n_transits,
            n_points_in_transit=n_points,
            v_shape_metric=v_shape_metric,
            statistics=stats,
            quality_flags=quality_flags,
            ambiguity_flags=ambiguity_flags,
            provenance={
                "method": "astropy.timeseries.BoxLeastSquares",
                "objective": cfg.objective,
                "config": asdict(cfg),
                "source_sha256": source_sha256,
                "candidate_signature_sha256": candidate_signature,
                "discovery_mode": (preprocessing_provenance or {}).get("discovery_mode", "single_source"),  # noqa: E501
                "source_fits_sha256s": (preprocessing_provenance or {}).get("source_fits_sha256s", [source_sha256] if source_sha256 else []),  # noqa: E501
                "snr_field": "astropy_depth_snr",
            },
        )
        candidates.append(cand)

    periodogram = {
        "period": p_arr,
        "power": pow_arr,
        "duration": dur_arr,
        "transit_time": tt_arr,
        "depth": depth_arr,
        "depth_snr": snr_arr,
    }

    return BLSSearchResult(
        source_path=source_path,
        source_sha256=source_sha256,
        target_id=target_id,
        config=cfg,
        preprocessing_provenance=preprocessing_provenance or {},
        usable_baseline_days=baseline,
        n_observations=n_obs,
        periods_evaluated=int(len(p_arr)),
        durations_evaluated=int(len(durations)),
        period_grid_min_days=float(np.min(p_arr)) if len(p_arr) else None,
        period_grid_max_days=float(np.max(p_arr)) if len(p_arr) else None,
        candidates=candidates,
        periodogram=periodogram,
        warnings=warnings,
        limitations=limitations,
    )


def search_bls_from_preprocessing(
    result: Any,
    config: BLSSearchConfig | str | Path | None = None,
) -> BLSSearchResult:
    """Run BLS on a PreprocessingResult's combined valid observations."""
    return search_bls(
        result.combined_time_bkjd,
        result.combined_flux,
        result.combined_flux_err,
        config=config,
        target_id=result.kepid,
        source_path=result.source_path,
        source_sha256=result.source_sha256,
        preprocessing_provenance=result.to_metadata(),
    )
