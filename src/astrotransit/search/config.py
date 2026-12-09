"""Search configuration loading."""

from __future__ import annotations

from pathlib import Path

from astrotransit.config import load_config, load_yaml
from astrotransit.search.models import BLSSearchConfig


class SearchConfigError(ValueError):
    """Raised when BLS/search configuration is invalid."""


def validate_search_config(config: BLSSearchConfig) -> None:
    """Validate search config with clear, actionable errors.

    Does not silently alter parameters.
    """
    if config.period_min_days <= 0 or config.period_max_days <= 0:
        raise SearchConfigError("period_min_days and period_max_days must be > 0")
    if config.period_min_days >= config.period_max_days:
        raise SearchConfigError(
            f"period_min_days ({config.period_min_days}) must be < "
            f"period_max_days ({config.period_max_days})"
        )
    if config.duration_min_hours <= 0 or config.duration_max_hours <= 0:
        raise SearchConfigError("duration_min_hours and duration_max_hours must be > 0")
    if config.duration_min_hours >= config.duration_max_hours:
        raise SearchConfigError(
            f"duration_min_hours ({config.duration_min_hours}) must be < "
            f"duration_max_hours ({config.duration_max_hours})"
        )

    max_duration_days = config.duration_max_hours / 24.0
    if max_duration_days >= config.period_min_days:
        raise SearchConfigError(
            "Invalid BLS period/duration configuration: duration_max_hours must correspond "
            "to a duration shorter than period_min_days. "
            f"Got duration_max_hours={config.duration_max_hours} h "
            f"({max_duration_days:.6g} days) and period_min_days={config.period_min_days} days. "
            "Astropy BoxLeastSquares requires max(duration) < min(period). "
            "Reduce duration_max_hours or increase period_min_days in the search config; "
            "do not silently change search parameters."
        )

    if config.min_n_transits < 1:
        raise SearchConfigError("min_n_transits must be >= 1")
    if config.frequency_factor <= 0:
        raise SearchConfigError("frequency_factor must be > 0")
    if config.n_durations < 1:
        raise SearchConfigError("n_durations must be >= 1")
    if config.top_n_peaks < 1:
        raise SearchConfigError("top_n_peaks must be >= 1")
    if config.max_periods < 1:
        raise SearchConfigError("max_periods must be >= 1")
    if config.min_observations < 1:
        raise SearchConfigError("min_observations must be >= 1")
    if config.min_baseline_fraction <= 0:
        raise SearchConfigError("min_baseline_fraction must be > 0")
    if config.objective not in {"likelihood", "snr"}:
        raise SearchConfigError("objective must be 'likelihood' or 'snr'")


def load_search_config(name_or_path: str | Path = "search") -> BLSSearchConfig:
    if isinstance(name_or_path, BLSSearchConfig):
        return name_or_path
    if isinstance(name_or_path, Path) or (
        isinstance(name_or_path, str)
        and (
            name_or_path.endswith((".yaml", ".yml"))
            or "/" in name_or_path
            or "\\" in name_or_path
        )
    ):
        raw = load_yaml(Path(name_or_path))
    else:
        raw = load_config(str(name_or_path))
    p = raw.get("search", raw)
    cfg = BLSSearchConfig(
        period_min_days=float(p.get("period_min_days", BLSSearchConfig.period_min_days)),
        period_max_days=float(p.get("period_max_days", BLSSearchConfig.period_max_days)),
        duration_min_hours=float(p.get("duration_min_hours", BLSSearchConfig.duration_min_hours)),
        duration_max_hours=float(p.get("duration_max_hours", BLSSearchConfig.duration_max_hours)),
        n_durations=int(p.get("n_durations", BLSSearchConfig.n_durations)),
        min_n_transits=int(p.get("min_n_transits", BLSSearchConfig.min_n_transits)),
        frequency_factor=float(p.get("frequency_factor", BLSSearchConfig.frequency_factor)),
        max_periods=int(p.get("max_periods", BLSSearchConfig.max_periods)),
        top_n_peaks=int(p.get("top_n_peaks", BLSSearchConfig.top_n_peaks)),
        peak_min_separation_factor=float(
            p.get("peak_min_separation_factor", BLSSearchConfig.peak_min_separation_factor)
        ),
        power_threshold=(
            None if p.get("power_threshold", None) is None else float(p["power_threshold"])
        ),
        snr_threshold=(
            None if p.get("snr_threshold", None) is None else float(p["snr_threshold"])
        ),
        objective=str(p.get("objective", BLSSearchConfig.objective)),
        min_observations=int(p.get("min_observations", BLSSearchConfig.min_observations)),
        min_baseline_fraction=float(
            p.get("min_baseline_fraction", BLSSearchConfig.min_baseline_fraction)
        )
    )
    validate_search_config(cfg)
    return cfg
