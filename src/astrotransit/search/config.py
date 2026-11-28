"""Search configuration loading."""

from __future__ import annotations

from pathlib import Path

from astrotransit.config import load_config, load_yaml
from astrotransit.search.models import BLSSearchConfig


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
    return BLSSearchConfig(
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
        snr_threshold=(None if p.get("snr_threshold", None) is None else float(p["snr_threshold"])),
        objective=str(p.get("objective", BLSSearchConfig.objective)),
        min_observations=int(p.get("min_observations", BLSSearchConfig.min_observations)),
        min_baseline_fraction=float(
            p.get("min_baseline_fraction", BLSSearchConfig.min_baseline_fraction)
        ),
    )
