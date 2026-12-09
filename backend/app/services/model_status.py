"""Authoritative unified model-status service (Phase 21).

Single source of truth for ``/health``, ``/ready`` and ``/metrics``. The two
model artifacts are always reported independently:

- **Serving model**: the Phase 5 AstroNet-derived checkpoint used by the
  existing inference service. Experimental on ASTROTRANSIT data; adequate
  ASTROTRANSIT-domain validation is pending.
- **Phase 19A training experiment**: an ASTROTRANSIT dual-branch run that
  completed as an engineering experiment. It is never loaded or served by
  this backend, has no scientifically selected threshold, and supports no
  scientific performance claim.

Checkpoint *presence*, hash *verification*, *loadability* and current
*loaded* state are separate facts, each reported only when actually checked
in this process. Answering a status query never loads a model and never
loads the Phase 19A checkpoint; the serving inference service still lazily
loads only the Phase 5 checkpoint on first inference, re-verifying its hash
independently at load time.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from astrotransit.models.astronet_inference import (
    DEFAULT_PHASE5_CHECKPOINT,
    MODEL_DOMAIN_LABEL,
    PHASE5_BEST_CHECKPOINT_SHA256,
    sha256_file,
)
from astrotransit.paths import data_dir, project_root

from ..core.config import settings as _settings
from ..schemas import ModelStatusResponse, ServingModelStatus, TrainingExperimentStatus

logger = logging.getLogger(__name__)

# --- Artifact identities (single definitions, reused by all endpoints) -----
SERVING_CHECKPOINT_PATH: Path = Path(DEFAULT_PHASE5_CHECKPOINT)
SERVING_EXPECTED_SHA256: str = PHASE5_BEST_CHECKPOINT_SHA256
SERVING_RUN_ID = "phase5_kepid_grouped_v1"


def resolve_serving_checkpoint_path() -> Path:
    """Serving checkpoint path: env override if provisioned, else the
    repository default. The inference loader and the status service share
    this resolver so they can never disagree about which file is served."""
    override = getattr(_settings, "serving_checkpoint_path", None)
    if override:
        return _resolve(Path(override))
    return _resolve(SERVING_CHECKPOINT_PATH)


def resolve_serving_expected_sha256() -> str:
    """Expected serving SHA-256: env override if set, else the pinned hash."""
    override = getattr(_settings, "serving_checkpoint_sha256", None)
    if override:
        return str(override).lower()
    return SERVING_EXPECTED_SHA256

PHASE19A_DIR_NAME = "phase19a_dualbranch_experimental_20261209T160956Z"
# ``None`` resolves to ``data_dir("models") / PHASE19A_DIR_NAME`` at call time.
PHASE19A_DIR: Path | None = None
PHASE19A_BEST_EXPECTED_SHA256 = (
    "390077e6a9177009ab76577f31636032c57ae5498f7dc988a83702b665c1235e"
)
PHASE19A_FINAL_EXPECTED_SHA256 = (
    "d768547b83446d5c1844c802b44e2bba25179dcfee8f2e972120ca14ad5ccbce"
)

_SERVING_VALIDATION_NOTE = (
    "Experimental Phase 5 AstroNet-derived serving checkpoint. Predictions on "
    "ASTROTRANSIT observations are experimental raw scores only; adequate "
    "ASTROTRANSIT-domain validation is pending and no scientific validation "
    "is claimed."
)
_TRAINING_VALIDATION_NOTE = (
    "Experimental training run only (Phase 19A). This dataset is insufficient "
    "for reliable ASTROTRANSIT CNN domain validation, threshold selection, or "
    "scientific performance claims. This artifact is not served by the backend."
)

# Hash cache keyed by resolved path + (size, mtime_ns). Status queries are
# frequent and checkpoints are large; a changed file changes size/mtime and
# is re-hashed. The inference loader always re-verifies independently.
_HASH_CACHE: dict[str, tuple[int, int, str]] = {}


def _resolve(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(project_root().resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _checkpoint_sha256(path: Path) -> str | None:
    """SHA-256 of ``path`` (cached), or ``None`` if it cannot be read."""
    try:
        stat = path.stat()
    except OSError:
        return None
    key = str(path.resolve())
    cached = _HASH_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
        return cached[2]
    try:
        digest = sha256_file(path)
    except OSError as exc:
        logger.warning("Failed to hash checkpoint %s: %s", path, exc)
        return None
    _HASH_CACHE[key] = (stat.st_size, stat.st_mtime_ns, digest)
    return digest


def _peek_serving_loaded_state() -> dict[str, Any]:
    """Peek (without loading) whether the serving singleton is loaded."""
    from . import analysis as analysis_service

    return analysis_service.peek_model_load_state()


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _nested_int(data: Any, *keys: str) -> int | None:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return _int_or_none(current)


def _load_phase19a_metadata(artifact_dir: Path) -> dict[str, Any] | None:
    path = artifact_dir / "run_metadata.json"
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # unreadable/malformed metadata: report honestly
        logger.warning("Failed to read Phase 19A metadata %s: %s", path, exc)
        return None
    return meta if isinstance(meta, dict) else None


def _serving_status(
    checkpoint_path: Path, expected_sha256: str, loaded_state: dict[str, Any]
) -> ServingModelStatus:
    present = checkpoint_path.is_file()
    actual = _checkpoint_sha256(checkpoint_path) if present else None
    verified = bool(
        present and actual is not None and actual.lower() == expected_sha256.lower()
    )
    loaded = bool(loaded_state.get("loaded"))
    load_error = loaded_state.get("load_error")
    if loaded:
        loadable: bool | None = True
        load_state = "loaded"
    elif load_error:
        loadable = False
        load_state = "load_failed"
    elif not verified:
        # The verified loader refuses missing/hash-mismatched checkpoints.
        loadable = False
        load_state = "blocked_unverified_checkpoint"
    else:
        # Present and hash-verified, but no load has been attempted here.
        loadable = None
        load_state = "unknown_not_checked"
    return ServingModelStatus(
        model_name=MODEL_DOMAIN_LABEL,
        artifact_role="serving",
        checkpoint_path=_display_path(checkpoint_path),
        expected_checkpoint_sha256=expected_sha256,
        checkpoint_present=present,
        checkpoint_sha256=actual,
        checkpoint_verified=verified,
        loadable=loadable,
        loaded=loaded,
        load_state=load_state,
        load_error=load_error if isinstance(load_error, dict) else None,
        experimental=True,
        scientifically_validated=False,
        domain_validation_status="not_domain_validated",
        validation_note=_SERVING_VALIDATION_NOTE,
    )


def _training_status(
    artifact_dir: Path, best_expected: str, final_expected: str
) -> TrainingExperimentStatus:
    best_path = artifact_dir / "best_model.keras"
    final_path = artifact_dir / "final_model.keras"
    best_present = best_path.is_file()
    final_present = final_path.is_file()
    best_actual = _checkpoint_sha256(best_path) if best_present else None
    final_actual = _checkpoint_sha256(final_path) if final_present else None

    metadata = _load_phase19a_metadata(artifact_dir)
    training_status = metadata.get("status") if metadata else None
    if not isinstance(training_status, str):
        training_status = None

    return TrainingExperimentStatus(
        experiment_name=PHASE19A_DIR_NAME,
        artifact_role="training_experiment",
        artifact_dir=_display_path(artifact_dir),
        directory_present=artifact_dir.is_dir(),
        metadata_present=metadata is not None,
        training_status=training_status,
        training_completed=training_status == "completed_experimental",
        epochs_run=_int_or_none(metadata.get("epochs_run")) if metadata else None,
        checkpoint_present=best_present,
        checkpoint_sha256=best_actual,
        expected_checkpoint_sha256=best_expected,
        checkpoint_verified=bool(
            best_present
            and best_actual is not None
            and best_actual.lower() == best_expected.lower()
        ),
        final_checkpoint_present=final_present,
        final_checkpoint_sha256=final_actual,
        expected_final_checkpoint_sha256=final_expected,
        final_checkpoint_verified=bool(
            final_present
            and final_actual is not None
            and final_actual.lower() == final_expected.lower()
        ),
        loaded=False,  # this backend never loads the Phase 19A checkpoint
        served=False,
        n_samples=_nested_int(metadata, "counts", "combined", "n_samples"),
        n_kepids=_nested_int(metadata, "counts", "combined", "n_kepids"),
        train_samples=_nested_int(
            metadata, "counts", "combined", "splits", "train", "n_samples"
        ),
        train_kepids=_nested_int(
            metadata, "counts", "combined", "splits", "train", "n_kepids"
        ),
        val_samples=_nested_int(
            metadata, "counts", "combined", "splits", "val", "n_samples"
        ),
        val_kepids=_nested_int(
            metadata, "counts", "combined", "splits", "val", "n_kepids"
        ),
        test_samples=_nested_int(
            metadata, "counts", "combined", "splits", "test", "n_samples"
        ),
        test_kepids=_nested_int(
            metadata, "counts", "combined", "splits", "test", "n_kepids"
        ),
        threshold_selected=False,
        threshold=None,
        experimental=True,
        scientifically_validated=False,
        domain_validation_status="not_domain_validated",
        validation_note=_TRAINING_VALIDATION_NOTE,
    )


def get_model_status(
    *,
    serving_checkpoint_path: Path | str | None = None,
    serving_expected_sha256: str | None = None,
    phase19a_dir: Path | str | None = None,
    phase19a_best_expected_sha256: str | None = None,
    phase19a_final_expected_sha256: str | None = None,
    loaded_state: dict[str, Any] | None = None,
) -> ModelStatusResponse:
    """Return the authoritative status of both model artifacts.

    Never loads a model. ``loaded_state`` may be injected by tests; by
    default the serving singleton state is peeked in ``services.analysis``.
    """
    serving_path = _resolve(
        serving_checkpoint_path if serving_checkpoint_path is not None
        else resolve_serving_checkpoint_path()
    )
    training_dir = _resolve(
        phase19a_dir if phase19a_dir is not None
        else (PHASE19A_DIR or data_dir("models") / PHASE19A_DIR_NAME)
    )
    peeked = loaded_state if loaded_state is not None else _peek_serving_loaded_state()
    return ModelStatusResponse(
        serving_model=_serving_status(
            serving_path,
            serving_expected_sha256 or resolve_serving_expected_sha256(),
            peeked,
        ),
        training_experiment=_training_status(
            training_dir,
            phase19a_best_expected_sha256 or PHASE19A_BEST_EXPECTED_SHA256,
            phase19a_final_expected_sha256 or PHASE19A_FINAL_EXPECTED_SHA256,
        ),
    )
