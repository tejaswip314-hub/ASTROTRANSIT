"""Checkpoint/cache for per-FITS preprocessing artifacts.

Immutable per-source artifact identity:
  source_sha256 + expected_kepid + quarter + preprocessing_config_fingerprint + schema_version

No pickle. JSON metadata + NPZ arrays. Atomic publish.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from astrotransit.preprocessing.models import (
    PreprocessingConfig,
    PreprocessingResult,
    SegmentMetadata,
)

SCHEMA_VERSION = "preprocessing_checkpoint_v1"

_ARRAY_FIELDS: tuple[str, ...] = (
    "time_bkjd",
    "raw_flux",
    "raw_flux_err",
    "quality",
    "cadenceno",
    "quarter",
    "segment_id",
    "is_valid",
    "exclusion_reason",
    "normalized_flux",
    "detrended_flux",
    "combined_time_bkjd",
    "combined_flux",
    "combined_flux_err",
    "combined_segment_id",
    "combined_quality",
    "combined_quarter",
    "combined_cadenceno",
)

_SCALAR_FIELDS: tuple[str, ...] = (
    "source_path",
    "source_sha256",
    "kepid",
    "quarter_header",
    "quality_column",
)


class CheckpointError(ValueError):
    """Invalid, incomplete, or incompatible checkpoint artifact."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_fingerprint(config: PreprocessingConfig) -> str:
    return _sha256_bytes(_json_dumps(asdict(config)).encode("utf-8"))


def artifact_id(
    *,
    source_sha256: str,
    expected_kepid: int,
    quarter: int | None,
    config: PreprocessingConfig,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    key = {
        "schema_version": schema_version,
        "source_sha256": str(source_sha256),
        "expected_kepid": int(expected_kepid),
        "quarter": None if quarter is None else int(quarter),
        "config_fingerprint": config_fingerprint(config),
    }
    return _sha256_bytes(_json_dumps(key).encode("utf-8"))


def artifact_paths(cache_root: str | Path, art_id: str) -> dict[str, Path]:
    root = Path(cache_root)
    d = root / art_id
    return {"dir": d, "meta": d / "meta.json", "arrays": d / "arrays.npz"}


_NONE_SENTINEL_DTYPE = np.float64


def _encode_array(arr: np.ndarray | None) -> np.ndarray:
    if arr is None:
        return np.array([], dtype=_NONE_SENTINEL_DTYPE)
    if arr.dtype == object:
        # exclusion_reason is object/str; store as unicode.
        return arr.astype("U")
    return arr


def _decode_array(arr: np.ndarray, *, was_none: bool) -> np.ndarray | None:
    if was_none:
        return None
    if arr.dtype.kind in {"U", "S"}:
        return arr.astype(object)
    return arr


def _segment_to_dict(seg: SegmentMetadata) -> dict[str, Any]:
    return asdict(seg)


def _segment_from_dict(d: dict[str, Any]) -> SegmentMetadata:
    return SegmentMetadata(**d)


def _config_from_meta(meta: dict[str, Any]) -> PreprocessingConfig:
    cfg = dict(meta.get("config") or {})
    # JSON round-trip turns tuples into lists.
    if "quality_column_preference" in cfg and isinstance(cfg["quality_column_preference"], list):
        cfg["quality_column_preference"] = tuple(cfg["quality_column_preference"])
    if "quality_ignore_bits" in cfg and isinstance(cfg["quality_ignore_bits"], list):
        cfg["quality_ignore_bits"] = tuple(int(x) for x in cfg["quality_ignore_bits"])
    return PreprocessingConfig(**cfg)


def _meta_payload(
    result: PreprocessingResult,
    *,
    expected_kepid: int,
    source_sha256: str,
    schema_version: str,
) -> dict[str, Any]:
    cfg = result.config
    none_arrays = [name for name in _ARRAY_FIELDS if getattr(result, name) is None]
    return {
        "schema_version": schema_version,
        "artifact_type": "preprocessing_result",
        "source_path": str(result.source_path),
        "source_sha256": str(source_sha256),
        "expected_kepid": int(expected_kepid),
        "observed_kepid": None if result.kepid is None else int(result.kepid),
        "quarter": None if result.quarter_header is None else int(result.quarter_header),
        "quality_column": result.quality_column,
        "config": asdict(cfg),
        "config_fingerprint": config_fingerprint(cfg),
        "segments": [_segment_to_dict(s) for s in result.segments],
        "summary": result.summary,
        "array_fields": list(_ARRAY_FIELDS),
        "none_arrays": none_arrays,
        "scalar_fields": list(_SCALAR_FIELDS),
    }


def _normalize_jsonlike(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _normalize_jsonlike(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_jsonlike(v) for v in obj]
    return obj


def _validate_meta(
    meta: dict[str, Any],
    *,
    expected_kepid: int,
    expected_quarter: int | None,
    expected_source_sha256: str,
    expected_config: PreprocessingConfig,
    schema_version: str,
) -> None:
    if meta.get("schema_version") != schema_version:
        raise CheckpointError(f"schema_version mismatch: {meta.get('schema_version')}")
    if meta.get("artifact_type") != "preprocessing_result":
        raise CheckpointError("artifact_type mismatch")
    if str(meta.get("source_sha256")) != str(expected_source_sha256):
        raise CheckpointError("source_sha256 mismatch")
    if int(meta.get("expected_kepid")) != int(expected_kepid):
        raise CheckpointError("expected_kepid mismatch")
    q = meta.get("quarter")
    qn = None if q is None else int(q)
    eq = None if expected_quarter is None else int(expected_quarter)
    if qn != eq:
        raise CheckpointError("quarter mismatch")
    if str(meta.get("config_fingerprint")) != config_fingerprint(expected_config):
        raise CheckpointError("config_fingerprint mismatch")
    # basic config equality guard (normalize tuple/list from JSON round-trip)
    if _normalize_jsonlike(asdict(expected_config)) != _normalize_jsonlike(meta.get("config")):
        raise CheckpointError("config mismatch")
    observed = meta.get("observed_kepid")
    if observed is not None and int(observed) != int(expected_kepid):
        raise CheckpointError("observed_kepid mismatch")


def save_checkpoint(
    result: PreprocessingResult,
    *,
    cache_root: str | Path,
    expected_kepid: int,
    expected_quarter: int | None,
    expected_source_sha256: str,
    schema_version: str = SCHEMA_VERSION,
) -> Path:
    """Atomically write a preprocessing artifact. Refuses to overwrite valid existing artifact."""
    if int(result.kepid) != int(expected_kepid):
        raise CheckpointError("result kepid does not match expected_kepid")
    if expected_quarter is not None and int(result.quarter_header) != int(expected_quarter):
        raise CheckpointError("result quarter does not match expected_quarter")
    if str(result.source_sha256) != str(expected_source_sha256):
        raise CheckpointError("result source_sha256 does not match expected_source_sha256")

    art_id = artifact_id(
        source_sha256=expected_source_sha256,
        expected_kepid=expected_kepid,
        quarter=expected_quarter,
        config=result.config,
        schema_version=schema_version,
    )
    paths = artifact_paths(cache_root, art_id)
    final_dir = paths["dir"]
    if final_dir.exists():
        # accept only if valid; never overwrite valid artifact
        try:
            load_checkpoint(
                cache_root,
                expected_kepid=expected_kepid,
                expected_quarter=expected_quarter,
                expected_source_sha256=expected_source_sha256,
                config=result.config,
                schema_version=schema_version,
            )
            return final_dir
        except Exception as exc:
            raise CheckpointError(
                f"existing artifact is invalid; refusing silent overwrite: {exc}"
            ) from exc

    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / f".tmp-{art_id}-{uuid.uuid4().hex}"
    tmp_dir.mkdir(parents=False, exist_ok=False)
    try:
        meta = _meta_payload(
            result,
            expected_kepid=expected_kepid,
            source_sha256=expected_source_sha256,
            schema_version=schema_version,
        )
        arrays = {}
        for name in _ARRAY_FIELDS:
            val = getattr(result, name)
            arrays[name] = _encode_array(val)
        npz_tmp = tmp_dir / "arrays.npz"
        meta_tmp = tmp_dir / "meta.json"
        np.savez_compressed(npz_tmp, **arrays)
        # compute hashes after write
        meta["arrays_sha256"] = _sha256_file(npz_tmp)
        meta["arrays_keys"] = sorted(arrays.keys())
        meta_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        meta["meta_sha256_self_excluded"] = True

        # verify before publish
        _validate_meta(meta, expected_kepid=expected_kepid, expected_quarter=expected_quarter,
                       expected_source_sha256=expected_source_sha256, expected_config=result.config,
                       schema_version=schema_version)
        loaded_meta = json.loads(meta_tmp.read_text(encoding="utf-8"))
        if loaded_meta.get("arrays_sha256") != _sha256_file(npz_tmp):
            raise CheckpointError("arrays hash mismatch before publish")
        # ensure loadable
        with np.load(npz_tmp, allow_pickle=False) as z:
            missing = [k for k in _ARRAY_FIELDS if k not in z.files]
            if missing:
                raise CheckpointError(f"missing arrays before publish: {missing}")

        os.replace(str(tmp_dir), str(final_dir))
        return final_dir
    except Exception:
        # leave no partial final dir; temp may remain for inspection but is never accepted
        try:
            if tmp_dir.exists() and not final_dir.exists():
                # best-effort cleanup of temp contents
                for p in sorted(tmp_dir.glob("*")):
                    try:
                        p.unlink()
                    except Exception:
                        pass
                try:
                    tmp_dir.rmdir()
                except Exception:
                    pass
        except Exception:
            pass
        raise


def load_checkpoint(
    cache_root: str | Path,
    *,
    expected_kepid: int,
    expected_quarter: int | None,
    expected_source_sha256: str,
    config: PreprocessingConfig,
    schema_version: str = SCHEMA_VERSION,
) -> PreprocessingResult:
    """Load and validate a checkpoint artifact. Never accepts invalid/incomplete artifacts."""
    art_id = artifact_id(
        source_sha256=expected_source_sha256,
        expected_kepid=expected_kepid,
        quarter=expected_quarter,
        config=config,
        schema_version=schema_version,
    )
    paths = artifact_paths(cache_root, art_id)
    meta_path = paths["meta"]
    npz_path = paths["arrays"]
    if not paths["dir"].exists():
        raise CheckpointError("artifact missing")
    if not meta_path.exists() or not npz_path.exists():
        raise CheckpointError("artifact incomplete")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _validate_meta(meta, expected_kepid=expected_kepid, expected_quarter=expected_quarter,
                   expected_source_sha256=expected_source_sha256, expected_config=config,
                   schema_version=schema_version)

    actual_arrays_hash = _sha256_file(npz_path)
    if meta.get("arrays_sha256") != actual_arrays_hash:
        raise CheckpointError("arrays_sha256 mismatch")

    none_arrays = set(meta.get("none_arrays", []))
    with np.load(npz_path, allow_pickle=False) as z:
        missing = [k for k in _ARRAY_FIELDS if k not in z.files]
        if missing:
            raise CheckpointError(f"missing arrays: {missing}")
        arrays = {
            name: _decode_array(z[name], was_none=name in none_arrays)
            for name in _ARRAY_FIELDS
        }

    # reconstruct config from meta (verified equal)
    cfg = _config_from_meta(meta)
    segments = [_segment_from_dict(s) for s in meta.get("segments", [])]
    result = PreprocessingResult(
        source_path=Path(meta["source_path"]),
        source_sha256=str(meta["source_sha256"]),
        kepid=None if meta.get("observed_kepid") is None else int(meta["observed_kepid"]),
        quarter_header=None if meta.get("quarter") is None else int(meta["quarter"]),
        config=cfg,
        time_bkjd=np.asarray(arrays["time_bkjd"]),
        raw_flux=np.asarray(arrays["raw_flux"]),
        raw_flux_err=np.asarray(arrays["raw_flux_err"]),
        quality=np.asarray(arrays["quality"]),
        quality_column=str(meta["quality_column"]),
        cadenceno=None if arrays["cadenceno"] is None else np.asarray(arrays["cadenceno"]),
        quarter=np.asarray(arrays["quarter"]),
        segment_id=np.asarray(arrays["segment_id"]),
        is_valid=np.asarray(arrays["is_valid"]).astype(bool),
        exclusion_reason=np.asarray(arrays["exclusion_reason"]).astype(object),
        normalized_flux=np.asarray(arrays["normalized_flux"]),
        detrended_flux=np.asarray(arrays["detrended_flux"]),
        combined_time_bkjd=np.asarray(arrays["combined_time_bkjd"]),
        combined_flux=np.asarray(arrays["combined_flux"]),
        combined_flux_err=np.asarray(arrays["combined_flux_err"]),
        combined_segment_id=np.asarray(arrays["combined_segment_id"]),
        combined_quality=np.asarray(arrays["combined_quality"]),
        combined_quarter=np.asarray(arrays["combined_quarter"]),
        combined_cadenceno=(
            None
            if arrays["combined_cadenceno"] is None
            else np.asarray(arrays["combined_cadenceno"])
        ),
        segments=segments,
        summary=meta.get("summary", {}),
    )
    # final identity checks
    if str(result.source_sha256) != str(expected_source_sha256):
        raise CheckpointError("loaded source_sha256 mismatch")
    if result.kepid is not None and int(result.kepid) != int(expected_kepid):
        raise CheckpointError("loaded kepid mismatch")
    if expected_quarter is not None and int(result.quarter_header) != int(expected_quarter):
        raise CheckpointError("loaded quarter mismatch")
    return result
