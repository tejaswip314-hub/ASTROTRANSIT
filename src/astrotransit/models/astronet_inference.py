"""Isolated inference interface for the external AstroNet TF2 checkpoint.

Phase 10: inference integration only. No training, no fine-tuning, no
calibration, no threshold tuning, no test-data access.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from astrotransit.adapter.models import AdapterResult

PHASE5_BEST_CHECKPOINT_SHA256 = "088949d52e4a0ba093c524ca79ce8f25d406a78b50cc34f5fe96a6cbd76764fa"
DEFAULT_PHASE5_CHECKPOINT = Path(
    "external/astronet_tf2/artifacts/runs/phase5_kepid_grouped_v1/checkpoints/best_model.keras"
)
EXPECTED_INPUTS = {
    "global_view": (2001, 1),
    "local_view": (201, 1),
}
EXPECTED_OUTPUT_SHAPE = (1,)
EXPECTED_OUTPUT_ACTIVATION = "sigmoid"
MODEL_DOMAIN_LABEL = "experimental_astronet_tf2_phase5_external_checkpoint"


class AstroNetInferenceError(ValueError):
    """Raised for fail-closed inference validation/loading errors."""

    def __init__(self, code: str, message: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.diagnostics = diagnostics or {}


@dataclass(frozen=True)
class InferenceResult:
    """Structured inference output for one adapted candidate."""

    status: str  # "ok"
    candidate_id: str
    kepid: int
    score: float
    score_name: str
    model_name: str
    checkpoint_path: str
    checkpoint_sha256: str
    adapter_config_hash: str | None
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InferenceFailure:
    """Structured fail-closed inference failure."""

    status: str  # "failed"
    candidate_id: str | None
    kepid: int | None
    error_code: str
    reason: str
    diagnostics: dict[str, Any]
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_hash(path: str | Path, expected_sha256: str) -> str:
    p = Path(path)
    if not p.exists():
        raise AstroNetInferenceError(
            "checkpoint_missing",
            f"Checkpoint not found: {p}",
            {"path": str(p)},
        )
    actual = sha256_file(p)
    if actual.lower() != expected_sha256.lower():
        raise AstroNetInferenceError(
            "checkpoint_hash_mismatch",
            "Checkpoint SHA-256 does not match expected value; refusing to load.",
            {"path": str(p), "expected_sha256": expected_sha256, "actual_sha256": actual},
        )
    return actual


def _validate_adapter_result(result: Any) -> AdapterResult:
    if not isinstance(result, AdapterResult):
        raise AstroNetInferenceError(
            "invalid_adapter_result",
            f"Expected AdapterResult, got {type(result).__name__}",
        )
    if result.status != "ok":
        raise AstroNetInferenceError(
            "adapter_result_not_ok",
            f"AdapterResult status is not ok: {result.status!r}",
            {"candidate_id": result.candidate_id, "kepid": result.kepid},
        )

    for name, expected_shape in EXPECTED_INPUTS.items():
        arr = getattr(result, name, None)
        if not isinstance(arr, np.ndarray):
            raise AstroNetInferenceError(
                "invalid_input_type",
                f"{name} must be a numpy ndarray",
                {"candidate_id": result.candidate_id, "kepid": result.kepid},
            )
        if arr.shape != expected_shape:
            raise AstroNetInferenceError(
                "invalid_input_shape",
                f"{name} has shape {arr.shape}, expected {expected_shape}",
                {"candidate_id": result.candidate_id, "kepid": result.kepid, "input": name},
            )
        if arr.dtype != np.float32:
            raise AstroNetInferenceError(
                "invalid_input_dtype",
                f"{name} has dtype {arr.dtype}, expected float32",
                {"candidate_id": result.candidate_id, "kepid": result.kepid, "input": name},
            )
        if not np.all(np.isfinite(arr)):
            raise AstroNetInferenceError(
                "nonfinite_input",
                f"{name} contains non-finite values",
                {"candidate_id": result.candidate_id, "kepid": result.kepid, "input": name},
            )
    return result


def _validate_model_contract(model: Any) -> dict[str, Any]:
    inputs = list(getattr(model, "inputs", []) or [])
    outputs = list(getattr(model, "outputs", []) or [])
    if len(inputs) != 2:
        raise AstroNetInferenceError(
            "model_input_contract_mismatch",
            f"Expected 2 model inputs, got {len(inputs)}",
            {"input_names": [getattr(i, "name", None) for i in inputs]},
        )
    if len(outputs) != 1:
        raise AstroNetInferenceError(
            "model_output_contract_mismatch",
            f"Expected 1 model output, got {len(outputs)}",
            {"output_names": [getattr(o, "name", None) for o in outputs]},
        )

    seen: dict[str, tuple[int | None, ...]] = {}
    for inp in inputs:
        name = str(getattr(inp, "name", "")).split(":")[0]
        shape = tuple(int(d) if d is not None else None for d in inp.shape)
        # shape includes batch dim
        seen[name] = shape
        expected = EXPECTED_INPUTS.get(name)
        if expected is None:
            raise AstroNetInferenceError(
                "model_input_contract_mismatch",
                f"Unexpected model input name: {name!r}",
                {"expected_inputs": EXPECTED_INPUTS, "actual_inputs": seen},
            )
        if shape != (None, expected[0], expected[1]):
            raise AstroNetInferenceError(
                "model_input_contract_mismatch",
                f"Input {name!r} has shape {shape}, expected {(None, expected[0], expected[1])}",
                {"expected_inputs": EXPECTED_INPUTS, "actual_inputs": seen},
            )

    if set(seen.keys()) != set(EXPECTED_INPUTS.keys()):
        raise AstroNetInferenceError(
            "model_input_contract_mismatch",
            "Model input names do not match expected contract",
            {"expected_inputs": list(EXPECTED_INPUTS.keys()), "actual_inputs": list(seen.keys())},
        )

    out_shape = tuple(int(d) if d is not None else None for d in outputs[0].shape)
    if out_shape != (None, EXPECTED_OUTPUT_SHAPE[0]):
        raise AstroNetInferenceError(
            "model_output_contract_mismatch",
            f"Output has shape {out_shape}, expected {(None, EXPECTED_OUTPUT_SHAPE[0])}",
            {"actual_output_shape": out_shape},
        )

    return {
        "input_names": list(seen.keys()),
        "input_shapes": {k: list(v) for k, v in seen.items()},
        "output_shape": list(out_shape),
    }


def load_verified_astronet_model(
    checkpoint_path: str | Path = DEFAULT_PHASE5_CHECKPOINT,
    *,
    expected_sha256: str = PHASE5_BEST_CHECKPOINT_SHA256,
) -> tuple[Any, dict[str, Any]]:
    """Load and validate the verified AstroNet checkpoint. Fail closed."""
    checkpoint_path = Path(checkpoint_path)
    actual_sha256 = verify_checkpoint_hash(checkpoint_path, expected_sha256)

    try:
        import tensorflow as tf  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - environment dependent
        raise AstroNetInferenceError(
            "tensorflow_unavailable",
            f"TensorFlow/Keras unavailable: {exc}",
        ) from exc

    try:
        model = tf.keras.models.load_model(checkpoint_path, compile=False)
    except Exception as exc:
        raise AstroNetInferenceError(
            "model_load_failed",
            f"Failed to load checkpoint: {type(exc).__name__}: {exc}",
            {"path": str(checkpoint_path), "sha256": actual_sha256},
        ) from exc

    contract = _validate_model_contract(model)
    metadata = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": actual_sha256,
        "expected_sha256": expected_sha256,
        "model_contract": contract,
        "tensorflow_version": getattr(tf, "__version__", None),
        "keras_version": getattr(getattr(tf, "keras", None), "__version__", None),
    }
    return model, metadata


class AstroNetInferenceService:
    """Deterministic inference wrapper for a verified AstroNet checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_PHASE5_CHECKPOINT,
        *,
        expected_sha256: str = PHASE5_BEST_CHECKPOINT_SHA256,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.expected_sha256 = expected_sha256
        self.model, self.model_metadata = load_verified_astronet_model(
            self.checkpoint_path, expected_sha256=self.expected_sha256
        )

    def predict_adapter_result(
        self, result: AdapterResult
    ) -> InferenceResult | InferenceFailure:
        try:
            validated = _validate_adapter_result(result)
            global_input = np.asarray(validated.global_view, dtype=np.float32).reshape(1, 2001, 1)
            local_input = np.asarray(validated.local_view, dtype=np.float32).reshape(1, 201, 1)

            # Preserve explicit input ordering by name.
            model_inputs = {"global_view": global_input, "local_view": local_input}
            raw = self.model(model_inputs, training=False)
            pred = np.asarray(raw, dtype=np.float32)

            if pred.shape != (1, 1):
                raise AstroNetInferenceError(
                    "invalid_output_shape",
                    f"Model output shape {pred.shape}, expected (1, 1)",
                    {"candidate_id": validated.candidate_id, "kepid": validated.kepid},
                )
            if not np.all(np.isfinite(pred)):
                raise AstroNetInferenceError(
                    "nonfinite_output",
                    "Model output contains non-finite values",
                    {"candidate_id": validated.candidate_id, "kepid": validated.kepid},
                )
            score = float(pred.reshape(-1)[0])
            if not np.isfinite(score) or score < 0.0 or score > 1.0:
                raise AstroNetInferenceError(
                    "output_out_of_range",
                    f"Model score out of [0,1]: {score}",
                    {"candidate_id": validated.candidate_id, "kepid": validated.kepid},
                )

            adapter_hash = None
            if isinstance(validated.provenance, dict):
                adapter_hash = validated.provenance.get("config_hash")

            provenance = {
                "domain_label": MODEL_DOMAIN_LABEL,
                "experimental": True,
                "scientifically_validated": False,
                "checkpoint_path": str(self.checkpoint_path),
                "checkpoint_sha256": self.model_metadata["checkpoint_sha256"],
                "model_contract": self.model_metadata["model_contract"],
                "adapter_provenance": validated.provenance,
            }
            return InferenceResult(
                status="ok",
                candidate_id=validated.candidate_id,
                kepid=validated.kepid,
                score=score,
                score_name="raw_sigmoid_output",
                model_name=MODEL_DOMAIN_LABEL,
                checkpoint_path=str(self.checkpoint_path),
                checkpoint_sha256=self.model_metadata["checkpoint_sha256"],
                adapter_config_hash=adapter_hash,
                provenance=provenance,
            )
        except AstroNetInferenceError as exc:
            return InferenceFailure(
                status="failed",
                candidate_id=getattr(result, "candidate_id", None),
                kepid=getattr(result, "kepid", None),
                error_code=exc.code,
                reason=exc.message,
                diagnostics=exc.diagnostics,
                provenance={
                    "domain_label": MODEL_DOMAIN_LABEL,
                    "experimental": True,
                    "scientifically_validated": False,
                    "checkpoint_path": str(self.checkpoint_path),
                    "expected_sha256": self.expected_sha256,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return InferenceFailure(
                status="failed",
                candidate_id=getattr(result, "candidate_id", None),
                kepid=getattr(result, "kepid", None),
                error_code="unexpected_error",
                reason=f"unexpected inference error: {type(exc).__name__}: {exc}",
                diagnostics={},
                provenance={
                    "domain_label": MODEL_DOMAIN_LABEL,
                    "experimental": True,
                    "scientifically_validated": False,
                    "checkpoint_path": str(self.checkpoint_path),
                    "expected_sha256": self.expected_sha256,
                },
            )


def predict_from_adapter_result(
    result: AdapterResult,
    *,
    checkpoint_path: str | Path = DEFAULT_PHASE5_CHECKPOINT,
    expected_sha256: str = PHASE5_BEST_CHECKPOINT_SHA256,
) -> InferenceResult | InferenceFailure:
    """Convenience wrapper that verifies and loads the checkpoint before inference."""
    try:
        service = AstroNetInferenceService(checkpoint_path, expected_sha256=expected_sha256)
    except AstroNetInferenceError as exc:
        return InferenceFailure(
            status="failed",
            candidate_id=getattr(result, "candidate_id", None),
            kepid=getattr(result, "kepid", None),
            error_code=exc.code,
            reason=exc.message,
            diagnostics=exc.diagnostics,
            provenance={
                "domain_label": MODEL_DOMAIN_LABEL,
                "experimental": True,
                "scientifically_validated": False,
                "checkpoint_path": str(checkpoint_path),
                "expected_sha256": expected_sha256,
            },
        )
    return service.predict_adapter_result(result)
