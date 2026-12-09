"""Strict loader for ASTROTRANSIT supervised CNN dataset artifacts.

Reads existing NPZ shards/metadata only. Does not build datasets, run BLS,
download data, or train models.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from astrotransit.dataset.config import load_dataset_config
from astrotransit.dataset.models import DatasetConfig

ALLOWED_SPLITS = ("train", "val", "test")
REQUIRED_NPZ_KEYS = {"X", "y", "sample_ids", "coverage_mask"}
REQUIRED_METADATA_COLUMNS = {
    "sample_id",
    "split",
    "included_in_supervised_arrays",
    "label",
    "kepid",
}


class DatasetLoaderError(ValueError):
    """Raised when a dataset artifact is missing, invalid, or inconsistent."""


@dataclass(frozen=True)
class SplitDataset:
    split: str
    X: np.ndarray
    y: np.ndarray
    sample_ids: np.ndarray
    coverage_mask: np.ndarray


@dataclass(frozen=True)
class LoadedDataset:
    dataset_dir: Path
    dataset_id: str | None
    representation: str
    n_bins: int
    n_channels: int
    splits: dict[str, SplitDataset]

    @property
    def train(self) -> SplitDataset:
        return self.splits["train"]

    @property
    def val(self) -> SplitDataset:
        return self.splits["val"]

    @property
    def test(self) -> SplitDataset:
        return self.splits["test"]


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetLoaderError(f"Missing required dataset file: {path}") from exc
    except Exception as exc:
        raise DatasetLoaderError(f"Invalid JSON file {path}: {exc}") from exc


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise DatasetLoaderError(f"Metadata CSV has no header: {path}")
            return [dict(row) for row in reader]
    except FileNotFoundError as exc:
        raise DatasetLoaderError(f"Missing required dataset file: {path}") from exc
    except DatasetLoaderError:
        raise
    except Exception as exc:
        raise DatasetLoaderError(f"Invalid CSV file {path}: {exc}") from exc


def _parse_bool(value: Any, *, field: str, sample_id: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes"}:
            return True
        if v in {"false", "0", "no"}:
            return False
    raise DatasetLoaderError(
        f"Invalid boolean value for {field} (sample_id={sample_id!r}): {value!r}"
    )


def _parse_int(value: Any, *, field: str, sample_id: str) -> int:
    try:
        if isinstance(value, bool):
            raise TypeError("bool is not valid int field")
        return int(value)
    except Exception as exc:
        raise DatasetLoaderError(
            f"Invalid integer value for {field} (sample_id={sample_id!r}): {value!r}"
        ) from exc


def _expected_channels(representation: str) -> int:
    if representation == "flux_only":
        return 1
    if representation == "flux_plus_coverage":
        return 2
    raise DatasetLoaderError(
        "Unsupported dataset representation: "
        f"{representation!r}. Expected 'flux_only' or 'flux_plus_coverage'."
    )


def _resolve_dataset_config(
    dataset_dir: Path,
    dataset_config: DatasetConfig | str | Path | None,
) -> DatasetConfig:
    if isinstance(dataset_config, DatasetConfig):
        return dataset_config
    if dataset_config is not None:
        return load_dataset_config(dataset_config)
    audit_path = dataset_dir / "audit_report.json"
    if audit_path.exists():
        audit = _load_json(audit_path)
        cfg = ((audit.get("config") or {}).get("dataset") or None)
        if isinstance(cfg, dict):
            from astrotransit.dataset.config import validate_dataset_config

            ds_cfg = DatasetConfig(**cfg)
            validate_dataset_config(ds_cfg)
            return ds_cfg
    return load_dataset_config("dataset")


def _load_split_manifest(dataset_dir: Path) -> dict[str, Any]:
    manifest = _load_json(dataset_dir / "split_manifest.json")
    status = manifest.get("status")
    if status != "ok":
        raise DatasetLoaderError(
            "Dataset split manifest status is not ok; refusing to load for supervised training. "
            f"status={status!r}, manifest={dataset_dir / 'split_manifest.json'}"
        )
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise DatasetLoaderError("split_manifest.json is missing 'splits' object.")
    for split in ALLOWED_SPLITS:
        if split not in splits or not isinstance(splits.get(split), dict):
            raise DatasetLoaderError(f"split_manifest.json missing split entry: {split!r}")
    return manifest


def _load_supervised_metadata(dataset_dir: Path) -> list[dict[str, str]]:
    path = dataset_dir / "supervised_samples_metadata.csv"
    rows = _load_csv_rows(path)
    if not rows:
        # empty file is only valid when header exists but no samples; caller validates counts
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
        missing = REQUIRED_METADATA_COLUMNS - fields
        if missing:
            raise DatasetLoaderError(
                f"Supervised metadata missing required columns {sorted(missing)}: {path}"
            )
        return []
    missing = REQUIRED_METADATA_COLUMNS - set(rows[0].keys())
    if missing:
        raise DatasetLoaderError(
            f"Supervised metadata missing required columns {sorted(missing)}: {path}"
        )
    return rows


def _validate_and_group_metadata(
    rows: list[dict[str, str]],
) -> dict[str, list[dict[str, Any]]]:
    seen: set[str] = set()
    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in ALLOWED_SPLITS}
    for row in rows:
        sid = str(row.get("sample_id", "")).strip()
        if not sid:
            raise DatasetLoaderError("Supervised metadata row has missing sample_id.")
        if sid in seen:
            raise DatasetLoaderError(f"Duplicate sample_id in supervised metadata: {sid}")
        seen.add(sid)

        split = str(row.get("split", "")).strip()
        if split not in ALLOWED_SPLITS:
            raise DatasetLoaderError(
                f"Invalid or unsupported split for supervised sample {sid!r}: {split!r}. "
                f"Allowed splits: {list(ALLOWED_SPLITS)}"
            )

        included = _parse_bool(
            row.get("included_in_supervised_arrays"),
            field="included_in_supervised_arrays",
            sample_id=sid,
        )
        if included is not True:
            raise DatasetLoaderError(
                "Supervised metadata contains row not included_in_supervised_arrays=true: "
                f"sample_id={sid!r}. Use only supervised arrays for training."
            )

        label = _parse_int(row.get("label"), field="label", sample_id=sid)
        if label not in (0, 1):
            raise DatasetLoaderError(
                f"Invalid label for sample_id={sid!r}: {label!r}. Expected 0 or 1."
            )

        kepid = _parse_int(row.get("kepid"), field="kepid", sample_id=sid)
        by_split[split].append({"sample_id": sid, "label": label, "kepid": kepid, "row": row})

    # strict separation by KEPID across splits
    split_kepids: dict[str, set[int]] = {s: {r["kepid"] for r in rs} for s, rs in by_split.items()}
    for i, a in enumerate(ALLOWED_SPLITS):
        for b in ALLOWED_SPLITS[i + 1 :]:
            overlap = split_kepids[a] & split_kepids[b]
            if overlap:
                raise DatasetLoaderError(
                    "KEPID leakage across splits detected in supervised metadata: "
                    f"{a}∩{b} sample_kepids={sorted(overlap)[:10]}"
                )
    return by_split


def _list_split_shards(dataset_dir: Path, split: str) -> list[Path]:
    shard_dir = dataset_dir / "shards"
    if not shard_dir.exists():
        raise DatasetLoaderError(f"Missing shards directory: {shard_dir}")
    shards = sorted(shard_dir.glob(f"{split}_*.npz"))
    # validate naming/order deterministically
    parsed: list[tuple[int, int, Path]] = []
    for p in shards:
        parts = p.stem.split("_")
        if len(parts) != 3:
            raise DatasetLoaderError(f"Invalid shard filename: {p.name}")
        try:
            start = int(parts[1])
            end = int(parts[2])
        except Exception as exc:
            raise DatasetLoaderError(f"Invalid shard filename range: {p.name}") from exc
        if start < 0 or end <= start:
            raise DatasetLoaderError(f"Invalid shard range in filename: {p.name}")
        parsed.append((start, end, p))
    parsed.sort(key=lambda x: (x[0], x[1], x[2].name))
    # ensure contiguous, non-overlapping, starts at 0
    expected_start = 0
    for start, end, p in parsed:
        if start != expected_start:
            raise DatasetLoaderError(
                "Shard ranges are not contiguous or do not start at 0 for "
                f"split {split!r}: expected start {expected_start}, got {start} ({p.name})"
            )
        expected_start = end
    return [p for _, _, p in parsed]


def _load_split_arrays(
    dataset_dir: Path,
    split: str,
    *,
    allow_legacy_object_sample_ids: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards = _list_split_shards(dataset_dir, split)
    Xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ids: list[np.ndarray] = []
    covs: list[np.ndarray] = []
    for shard in shards:
        try:
            # Default: allow_pickle=False. Legacy builder shards stored sample_ids as object dtype
            # (requires pickle). New shards store fixed-width Unicode IDs (no pickle).
            # Pickle is NEVER enabled silently.
            try:
                with np.load(shard, allow_pickle=False) as z:
                    keys = set(z.files)
                    missing = REQUIRED_NPZ_KEYS - keys
                    extra = keys - REQUIRED_NPZ_KEYS
                    if missing:
                        raise DatasetLoaderError(
                            f"Shard missing keys {sorted(missing)}: {shard}"
                        )
                    if extra:
                        raise DatasetLoaderError(
                            f"Shard has unexpected keys {sorted(extra)}: {shard}"
                        )
                    X = np.asarray(z["X"])
                    y = np.asarray(z["y"])
                    sid = np.asarray(z["sample_ids"])
                    cov = np.asarray(z["coverage_mask"])
            except ValueError as exc:
                if "allow_pickle=False" not in str(exc):
                    raise
                if not allow_legacy_object_sample_ids:
                    raise DatasetLoaderError(
                        f"Shard {shard} contains object-dtype arrays that require pickle to read. "
                        "Loading pickled NPZ payloads is disabled by default because pickle can "
                        "execute arbitrary code. Re-export the dataset with non-object sample_ids, "
                        "or pass allow_legacy_object_sample_ids=True ONLY for trusted legacy "
                        "artifacts."
                    ) from exc
                with np.load(shard, allow_pickle=True) as z:
                    keys = set(z.files)
                    missing = REQUIRED_NPZ_KEYS - keys
                    extra = keys - REQUIRED_NPZ_KEYS
                    if missing:
                        raise DatasetLoaderError(
                            f"Shard missing keys {sorted(missing)}: {shard}"
                        ) from exc
                    if extra:
                        raise DatasetLoaderError(
                            f"Shard has unexpected keys {sorted(extra)}: {shard}"
                        ) from exc
                    X = np.asarray(z["X"])
                    y = np.asarray(z["y"])
                    sid_raw = z["sample_ids"]
                    cov = np.asarray(z["coverage_mask"])
                    # Only sample_ids may be object; all others must be numeric.
                    if not (hasattr(sid_raw, "dtype") and sid_raw.dtype == np.dtype(object)):
                        raise DatasetLoaderError(
                            f"Shard {shard}: sample_ids required pickle but is not object dtype"
                        ) from exc
                    if any(
                        hasattr(arr, "dtype") and arr.dtype == np.dtype(object)
                        for arr in (X, y, cov)
                    ):
                        raise DatasetLoaderError(
                            f"Shard {shard}: only sample_ids may use object dtype; "
                            "X/y/coverage_mask must be numeric and never pickled."
                        ) from exc
                    # Force string IDs (no arbitrary Python objects kept).
                    sid = np.array([str(v) for v in sid_raw.tolist()], dtype=object)
        except DatasetLoaderError:
            raise
        except Exception as exc:
            raise DatasetLoaderError(f"Failed to read NPZ shard {shard}: {exc}") from exc
        Xs.append(X)
        ys.append(y)
        ids.append(sid)
        covs.append(cov)

    if not shards:
        # empty split is allowed only if manifest/metadata agree (checked later)
        return (
            np.zeros((0, 0, 0), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.array([], dtype=object),
            np.zeros((0, 0), dtype=np.float32),
        )

    try:
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        sample_ids = np.concatenate(ids, axis=0)
        coverage_mask = np.concatenate(covs, axis=0)
    except Exception as exc:
        raise DatasetLoaderError(
            f"Failed to concatenate shards for split {split!r}: {exc}"
        ) from exc
    return X, y, sample_ids, coverage_mask


def _validate_split_arrays(
    *,
    split: str,
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: np.ndarray,
    coverage_mask: np.ndarray,
    n_bins: int,
    n_channels: int,
) -> SplitDataset:
    if X.ndim != 3:
        raise DatasetLoaderError(
            f"{split}: X must be 3D (N,n_bins,n_channels), got shape {X.shape}"
        )
    if y.ndim != 1:
        raise DatasetLoaderError(f"{split}: y must be 1D, got shape {y.shape}")
    if sample_ids.ndim != 1:
        raise DatasetLoaderError(f"{split}: sample_ids must be 1D, got shape {sample_ids.shape}")
    if coverage_mask.ndim != 2:
        raise DatasetLoaderError(
            f"{split}: coverage_mask must be 2D (N,n_bins), got shape {coverage_mask.shape}"
        )

    n = X.shape[0]
    if y.shape[0] != n or sample_ids.shape[0] != n or coverage_mask.shape[0] != n:
        raise DatasetLoaderError(
            f"{split}: sample count mismatch across arrays (X={X.shape[0]}, y={y.shape[0]}, "
            f"sample_ids={sample_ids.shape[0]}, coverage_mask={coverage_mask.shape[0]})"
        )
    if X.shape[1] != n_bins:
        raise DatasetLoaderError(
            f"{split}: X n_bins={X.shape[1]} does not match expected n_bins={n_bins}"
        )
    if X.shape[2] != n_channels:
        raise DatasetLoaderError(
            f"{split}: X channels={X.shape[2]} does not match expected n_channels={n_channels} "
            f"for configured representation"
        )
    if coverage_mask.shape[1] != n_bins:
        raise DatasetLoaderError(
            f"{split}: coverage_mask n_bins={coverage_mask.shape[1]} "
            f"does not match expected n_bins={n_bins}"
        )

    if not np.issubdtype(X.dtype, np.floating):
        raise DatasetLoaderError(f"{split}: X dtype must be floating, got {X.dtype}")
    if not np.isfinite(X).all():
        bad = np.argwhere(~np.isfinite(X))
        idx = tuple(int(v) for v in bad[0]) if len(bad) else None
        raise DatasetLoaderError(f"{split}: X contains non-finite values at index {idx}")
    if not np.issubdtype(y.dtype, np.integer):
        # allow float only if exact integers 0/1? no, be strict.
        raise DatasetLoaderError(f"{split}: y dtype must be integer, got {y.dtype}")
    if not np.isfinite(coverage_mask).all():
        raise DatasetLoaderError(f"{split}: coverage_mask contains non-finite values")

    labels = set(np.unique(y.astype(int)).tolist()) if n else set()
    if not labels.issubset({0, 1}):
        raise DatasetLoaderError(f"{split}: labels must be subset of {{0,1}}, got {sorted(labels)}")

    # sample IDs
    ids = []
    for i, v in enumerate(sample_ids.tolist()):
        if not isinstance(v, str) or not v.strip():
            raise DatasetLoaderError(f"{split}: sample_ids[{i}] is not a non-empty string")
        ids.append(v)
    if len(set(ids)) != len(ids):
        raise DatasetLoaderError(f"{split}: duplicate sample_ids in NPZ arrays")
    return SplitDataset(
        split=split,
        X=X.astype(np.float32, copy=False),
        y=y.astype(np.int64, copy=False),
        sample_ids=sample_ids.astype(object, copy=False),
        coverage_mask=coverage_mask.astype(np.float32, copy=False),
    )


def _metadata_repr_and_bins(rows: list[dict[str, Any]]) -> tuple[str | None, int | None]:
    reprs = {str(r["row"].get("representation")) for r in rows if r["row"].get("representation")}
    bins = {int(r["row"].get("n_bins")) for r in rows if str(r["row"].get("n_bins", "")).strip()}
    rep = next(iter(reprs)) if len(reprs) == 1 else None
    n_bins = next(iter(bins)) if len(bins) == 1 else None
    if len(reprs) > 1:
        raise DatasetLoaderError(f"Inconsistent representation values in metadata: {sorted(reprs)}")
    if len(bins) > 1:
        raise DatasetLoaderError(f"Inconsistent n_bins values in metadata: {sorted(bins)}")
    return rep, n_bins


def load_supervised_dataset(
    dataset_dir: str | Path,
    *,
    dataset_config: DatasetConfig | str | Path | None = None,
    expected_representation: str | None = None,
    expected_n_bins: int | None = None,
    allow_legacy_object_sample_ids: bool = False,
) -> LoadedDataset:
    """Load and strictly validate supervised train/val/test dataset artifacts.

    The model input is X only. y is the supervised target. No label/KEPID/KOI/matching
    provenance metadata is loaded as features.

    Security: pickle loading is disabled by default. Set allow_legacy_object_sample_ids=True
    only for trusted legacy datasets whose sample_ids are object arrays produced by known
    ASTROTRANSIT tooling.
    """
    root = Path(dataset_dir)
    if not root.exists():
        raise DatasetLoaderError(f"Dataset directory not found: {root}")

    cfg = _resolve_dataset_config(root, dataset_config)
    rep = expected_representation or cfg.representation
    n_bins = expected_n_bins or cfg.n_bins
    if rep not in cfg.supported_representations:
        raise DatasetLoaderError(
            "Representation "
            f"{rep!r} not supported by dataset config {cfg.supported_representations}"
        )
    if n_bins not in cfg.supported_n_bins:
        raise DatasetLoaderError(
            f"n_bins {n_bins} not supported by dataset config {cfg.supported_n_bins}"
        )
    n_channels = _expected_channels(rep)

    manifest = _load_split_manifest(root)
    meta_rows = _load_supervised_metadata(root)
    by_split_meta = _validate_and_group_metadata(meta_rows)
    for split in ALLOWED_SPLITS:
        if len(by_split_meta[split]) == 0:
            raise DatasetLoaderError(
                f"Supervised metadata has no samples for split {split!r}. "
                "A training-ready dataset requires non-empty train/val/test supervised splits."
            )

    # Metadata consistency for representation/n_bins
    all_meta = [r for split in ALLOWED_SPLITS for r in by_split_meta[split]]
    meta_rep, meta_bins = _metadata_repr_and_bins(all_meta)
    if meta_rep is not None and meta_rep != rep:
        raise DatasetLoaderError(
            "Metadata representation does not match expected/configured representation: "
            f"metadata={meta_rep!r}, expected={rep!r}. "
            "Do not silently change configured representation."
        )
    if meta_bins is not None and int(meta_bins) != int(n_bins):
        raise DatasetLoaderError(
            f"Metadata n_bins={meta_bins} does not match expected n_bins={n_bins}."
        )

    splits: dict[str, SplitDataset] = {}
    all_ids: set[str] = set()
    for split in ALLOWED_SPLITS:
        X, y, sample_ids, coverage_mask = _load_split_arrays(
            root, split, allow_legacy_object_sample_ids=allow_legacy_object_sample_ids
        )
        # handle case where empty split has no shards and loader returned placeholder
        if X.ndim == 3 and X.shape[1] == 0 and X.shape[2] == 0 and X.shape[0] == 0:
            X = np.zeros((0, n_bins, n_channels), dtype=np.float32)
            y = np.zeros((0,), dtype=np.int64)
            sample_ids = np.array([], dtype=object)
            coverage_mask = np.zeros((0, n_bins), dtype=np.float32)
        split_ds = _validate_split_arrays(
            split=split,
            X=X,
            y=y,
            sample_ids=sample_ids,
            coverage_mask=coverage_mask,
            n_bins=n_bins,
            n_channels=n_channels,
        )
        splits[split] = split_ds

        # IDs unique across splits
        ids = [str(x) for x in split_ds.sample_ids.tolist()]
        overlap = all_ids.intersection(ids)
        if overlap:
            raise DatasetLoaderError(f"Sample IDs leak across splits: {sorted(overlap)[:10]}")
        all_ids.update(ids)

        # metadata alignment
        meta_ids = [r["sample_id"] for r in by_split_meta[split]]
        if len(meta_ids) != len(ids):
            raise DatasetLoaderError(
                f"{split}: supervised metadata sample count ({len(meta_ids)}) does not match "
                f"NPZ sample count ({len(ids)}). Refusing to silently drop/repair."
            )
        if set(meta_ids) != set(ids):
            missing_in_npz = sorted(set(meta_ids) - set(ids))[:10]
            missing_in_meta = sorted(set(ids) - set(meta_ids))[:10]
            raise DatasetLoaderError(
                f"{split}: sample_id mismatch between supervised metadata and NPZ. "
                f"missing_in_npz={missing_in_npz}, missing_in_meta={missing_in_meta}"
            )
        # exact row-by-row alignment (NPZ order defines X/y order)
        meta_by_id = {r["sample_id"]: r for r in by_split_meta[split]}
        for i, sid in enumerate(ids):
            label = int(split_ds.y[i])
            meta_label = int(meta_by_id[sid]["label"])
            if label != meta_label:
                raise DatasetLoaderError(
                    f"{split}: label mismatch for sample_id={sid!r} at index {i}: "
                    f"npz={label}, metadata={meta_label}"
                )

        # manifest count consistency
        split_manifest = manifest["splits"].get(split, {})
        manifest_count = split_manifest.get("n_samples")
        if manifest_count is not None and int(manifest_count) != len(ids):
            raise DatasetLoaderError(
                f"{split}: split_manifest n_samples={manifest_count} "
                f"does not match NPZ count {len(ids)}"
            )

    # ensure metadata has no IDs missing from arrays (covered by per-split checks) and vice versa
    meta_all_ids = {r["sample_id"] for r in all_meta}
    if meta_all_ids != all_ids:
        raise DatasetLoaderError(
            "Supervised metadata sample IDs do not match NPZ sample IDs across splits."
        )

    dataset_id = None
    audit_path = root / "audit_report.json"
    if audit_path.exists():
        audit = _load_json(audit_path)
        dataset_id = audit.get("dataset_id")
    return LoadedDataset(
        dataset_dir=root,
        dataset_id=dataset_id,
        representation=rep,
        n_bins=n_bins,
        n_channels=n_channels,
        splits=splits,
    )
