"""Matching configuration loading."""

from __future__ import annotations

from pathlib import Path

from astrotransit.config import load_config, load_yaml
from astrotransit.matching.models import MatchingConfig


def load_matching_config(name_or_path: str | Path = "matching") -> MatchingConfig:
    if isinstance(name_or_path, MatchingConfig):
        return name_or_path
    if isinstance(name_or_path, Path) or (
        isinstance(name_or_path, str)
        and (
            name_or_path.endswith((".yaml", ".yml")) or "/" in name_or_path or "\\" in name_or_path
        )
    ):
        raw = load_yaml(Path(name_or_path))
    else:
        raw = load_config(str(name_or_path))
    p = raw.get("matching", raw)
    aliases = p.get("allow_aliases", MatchingConfig.allow_aliases)
    if isinstance(aliases, (list, tuple)):
        aliases = tuple(float(a) for a in aliases)
    else:
        aliases = MatchingConfig.allow_aliases
    return MatchingConfig(
        enabled=bool(p.get("enabled", MatchingConfig.enabled)),
        epoch_unit_verified=bool(p.get("epoch_unit_verified", MatchingConfig.epoch_unit_verified)),
        epoch_reference=str(p.get("epoch_reference", MatchingConfig.epoch_reference)),
        require_epoch_verification=bool(
            p.get("require_epoch_verification", MatchingConfig.require_epoch_verification)
        ),
        tolerances_validated=bool(
            p.get("tolerances_validated", MatchingConfig.tolerances_validated)
        ),
        period_tolerance_frac=float(
            p.get("period_tolerance_frac", MatchingConfig.period_tolerance_frac)
        ),
        alias_period_tolerance_frac=float(
            p.get("alias_period_tolerance_frac", MatchingConfig.alias_period_tolerance_frac)
        ),
        epoch_tolerance_days=float(
            p.get("epoch_tolerance_days", MatchingConfig.epoch_tolerance_days)
        ),
        duration_tolerance_frac=float(
            p.get("duration_tolerance_frac", MatchingConfig.duration_tolerance_frac)
        ),
        allow_aliases=aliases,
        ambiguous_margin=float(p.get("ambiguous_margin", MatchingConfig.ambiguous_margin)),
        min_match_score=float(p.get("min_match_score", MatchingConfig.min_match_score)),
        catalogue_snapshot_sha256=p.get(
            "catalogue_snapshot_sha256", MatchingConfig.catalogue_snapshot_sha256
        ),
        catalogue_snapshot_path=p.get(
            "catalogue_snapshot_path", MatchingConfig.catalogue_snapshot_path
        ),
    )
