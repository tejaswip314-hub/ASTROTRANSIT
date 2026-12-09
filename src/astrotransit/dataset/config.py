"""Dataset configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

from astrotransit.config import load_config, load_yaml
from astrotransit.dataset.models import DatasetConfig


class DatasetConfigError(ValueError):
    """Raised when dataset configuration is invalid."""


def load_dataset_config(name_or_path: str | Path = "dataset") -> DatasetConfig:
    if isinstance(name_or_path, DatasetConfig):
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
    p = raw.get("dataset", raw)

    cfg = DatasetConfig(
        dataset_version=str(p.get("dataset_version", DatasetConfig.dataset_version)),
        random_seed=int(p.get("random_seed", DatasetConfig.random_seed)),
        representation=str(p.get("representation", DatasetConfig.representation)),
        supported_representations=tuple(
            p.get("supported_representations", DatasetConfig.supported_representations)
        ),
        n_bins=int(p.get("n_bins", DatasetConfig.n_bins)),
        supported_n_bins=tuple(
            int(x) for x in p.get("supported_n_bins", DatasetConfig.supported_n_bins)
        ),
        phase_window_k_duration=float(
            p.get("phase_window_k_duration", DatasetConfig.phase_window_k_duration)
        ),
        min_half_phase=float(p.get("min_half_phase", DatasetConfig.min_half_phase)),
        max_half_phase=float(p.get("max_half_phase", DatasetConfig.max_half_phase)),
        transit_center_phase=float(
            p.get("transit_center_phase", DatasetConfig.transit_center_phase)
        ),
        bin_aggregation=str(p.get("bin_aggregation", DatasetConfig.bin_aggregation)),
        empty_bin_fill=str(p.get("empty_bin_fill", DatasetConfig.empty_bin_fill)),
        coverage_channel=str(p.get("coverage_channel", DatasetConfig.coverage_channel)),
        min_observations=int(p.get("min_observations", DatasetConfig.min_observations)),
        min_observed_transits=int(
            p.get("min_observed_transits", DatasetConfig.min_observed_transits)
        ),
        min_in_transit_points=int(
            p.get("min_in_transit_points", DatasetConfig.min_in_transit_points)
        ),
        min_occupied_bins=int(p.get("min_occupied_bins", DatasetConfig.min_occupied_bins)),
        max_empty_bin_fraction=float(
            p.get("max_empty_bin_fraction", DatasetConfig.max_empty_bin_fraction)
        ),
        min_in_transit_bins=int(p.get("min_in_transit_bins", DatasetConfig.min_in_transit_bins)),
        require_complete_match_evidence=bool(
            p.get("require_complete_match_evidence", DatasetConfig.require_complete_match_evidence)
        ),
        require_epoch_match=bool(p.get("require_epoch_match", DatasetConfig.require_epoch_match)),
        require_period_match=bool(
            p.get("require_period_match", DatasetConfig.require_period_match)
        ),
        reject_duration_contradiction=bool(
            p.get("reject_duration_contradiction", DatasetConfig.reject_duration_contradiction)
        ),
        ambiguous_outcomes_excluded=bool(
            p.get("ambiguous_outcomes_excluded", DatasetConfig.ambiguous_outcomes_excluded)
        ),
        exclude_mixed_label_kepids=bool(
            p.get("exclude_mixed_label_kepids", DatasetConfig.exclude_mixed_label_kepids)
        ),
        retain_distinct_candidates=bool(
            p.get("retain_distinct_candidates", DatasetConfig.retain_distinct_candidates)
        ),
        split_seed=int(p.get("split_seed", DatasetConfig.split_seed)),
        split_strategy=str(p.get("split_strategy", DatasetConfig.split_strategy)),
        train_frac=float(p.get("train_frac", DatasetConfig.train_frac)),
        val_frac=float(p.get("val_frac", DatasetConfig.val_frac)),
        test_frac=float(p.get("test_frac", DatasetConfig.test_frac)),
        min_targets_per_class_per_split=int(
            p.get("min_targets_per_class_per_split", DatasetConfig.min_targets_per_class_per_split)
        ),
        allow_small_dataset=bool(p.get("allow_small_dataset", DatasetConfig.allow_small_dataset)),
        storage_format=str(p.get("storage_format", DatasetConfig.storage_format)),
        shard_size=int(p.get("shard_size", DatasetConfig.shard_size)),
        compression=str(p.get("compression", DatasetConfig.compression)),
        write_checksums=bool(p.get("write_checksums", DatasetConfig.write_checksums)),
        config_hash_fields=tuple(p.get("config_hash_fields", DatasetConfig.config_hash_fields)),
    )
    validate_dataset_config(cfg)
    return cfg


def validate_dataset_config(cfg: DatasetConfig) -> None:
    if cfg.representation not in cfg.supported_representations:
        raise DatasetConfigError(f"unsupported representation: {cfg.representation}")
    if cfg.n_bins not in cfg.supported_n_bins:
        raise DatasetConfigError(
            f"unsupported n_bins: {cfg.n_bins}; supported {cfg.supported_n_bins}"
        )
    if cfg.n_bins <= 0:
        raise DatasetConfigError("n_bins must be > 0")
    if cfg.bin_aggregation not in {"median", "mean"}:
        raise DatasetConfigError("bin_aggregation must be median or mean")
    if cfg.empty_bin_fill not in {"nan"}:
        raise DatasetConfigError("empty_bin_fill must be 'nan' to preserve missingness")
    if cfg.coverage_channel not in {"fraction", "count_normalized"}:
        raise DatasetConfigError("coverage_channel must be fraction or count_normalized")
    if not (0 < cfg.min_half_phase <= cfg.max_half_phase <= 0.5):
        raise DatasetConfigError("invalid phase window bounds")
    if cfg.phase_window_k_duration <= 0:
        raise DatasetConfigError("phase_window_k_duration must be > 0")
    if cfg.max_empty_bin_fraction < 0 or cfg.max_empty_bin_fraction > 1:
        raise DatasetConfigError("max_empty_bin_fraction must be in [0,1]")
    if any(x < 0 for x in [cfg.train_frac, cfg.val_frac, cfg.test_frac]):
        raise DatasetConfigError("split fractions must be >= 0")
    if abs((cfg.train_frac + cfg.val_frac + cfg.test_frac) - 1.0) > 1e-6:
        raise DatasetConfigError("split fractions must sum to 1.0")
    if cfg.shard_size <= 0:
        raise DatasetConfigError("shard_size must be > 0")