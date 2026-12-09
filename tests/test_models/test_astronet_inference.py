from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from astrotransit.adapter.models import AdapterResult, ViewDiagnostics
from astrotransit.models.astronet_inference import (
    DEFAULT_PHASE5_CHECKPOINT,
    EXPECTED_INPUTS,
    PHASE5_BEST_CHECKPOINT_SHA256,
    AstroNetInferenceError,
    AstroNetInferenceService,
    InferenceFailure,
    InferenceResult,
    load_verified_astronet_model,
    sha256_file,
    verify_checkpoint_hash,
)


def _diag(name: str, n: int) -> ViewDiagnostics:
    return ViewDiagnostics(
        view_name=name,
        num_bins=n,
        bin_width=1.0,
        t_min=-1.0,
        t_max=1.0,
        n_input_points=100,
        n_empty_bins=0,
        n_nonempty_bins=n,
        empty_bin_fraction=0.0,
        nonempty_bin_fraction=1.0,
        min_bin_count=1,
        max_bin_count=2,
        median_input_values=0.0,
        median_view_before_center=0.0,
        min_view_after_center=-1.0,
        normalization_denominator=1.0,
    )


def _adapter_result(*, global_view=None, local_view=None, candidate_id="cand-1", kepid=1234567):
    gv = np.zeros((2001, 1), dtype=np.float32) if global_view is None else global_view
    lv = np.zeros((201, 1), dtype=np.float32) if local_view is None else local_view
    return AdapterResult(
        status="ok",
        candidate_id=candidate_id,
        kepid=kepid,
        global_view=gv,
        local_view=lv,
        global_diagnostics=_diag("global_view", 2001),
        local_diagnostics=_diag("local_view", 201),
        provenance={
            "adapter_spec_version": "astronet_view_adapter.v1-proposed",
            "config_hash": "abc123",
            "source_fits_sha256s": ["deadbeef"],
        },
    )


def _fake_service() -> AstroNetInferenceService:
    service = object.__new__(AstroNetInferenceService)
    service.checkpoint_path = Path("dummy.keras")
    service.expected_sha256 = PHASE5_BEST_CHECKPOINT_SHA256
    service.model_metadata = {
        "checkpoint_path": "dummy.keras",
        "checkpoint_sha256": PHASE5_BEST_CHECKPOINT_SHA256,
        "model_contract": {"input_names": ["global_view", "local_view"]},
    }
    service.model = None
    return service


def test_sha256_and_checkpoint_hash_verification(tmp_path: Path):
    p = tmp_path / "model.keras"
    p.write_bytes(b"checkpoint-bytes")
    expected = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    assert sha256_file(p) == expected
    assert verify_checkpoint_hash(p, expected) == expected

    with pytest.raises(AstroNetInferenceError) as exc:
        verify_checkpoint_hash(p, "0" * 64)
    assert exc.value.code == "checkpoint_hash_mismatch"


def test_checkpoint_hash_verification_missing(tmp_path: Path):
    with pytest.raises(AstroNetInferenceError) as exc:
        verify_checkpoint_hash(tmp_path / "missing.keras", "0" * 64)
    assert exc.value.code == "checkpoint_missing"


def test_input_shape_and_dtype_validation_rejects_bad_adapter():
    service = _fake_service()

    bad = _adapter_result(global_view=np.zeros((2000, 1), dtype=np.float32))
    out = AstroNetInferenceService.predict_adapter_result(service, bad)
    assert isinstance(out, InferenceFailure)
    assert out.error_code == "invalid_input_shape"

    bad_dtype = _adapter_result(local_view=np.zeros((201, 1), dtype=np.float64))
    out = AstroNetInferenceService.predict_adapter_result(service, bad_dtype)
    assert isinstance(out, InferenceFailure)
    assert out.error_code == "invalid_input_dtype"

    bad_nan = _adapter_result(global_view=np.full((2001, 1), np.nan, dtype=np.float32))
    out = AstroNetInferenceService.predict_adapter_result(service, bad_nan)
    assert isinstance(out, InferenceFailure)
    assert out.error_code == "nonfinite_input"


def test_rejects_non_ok_adapter_result():
    bad = _adapter_result()
    bad.status = "failed"
    service = _fake_service()
    out = AstroNetInferenceService.predict_adapter_result(service, bad)
    assert isinstance(out, InferenceFailure)
    assert out.error_code == "adapter_result_not_ok"


def test_model_contract_validation_rejects_wrong_inputs():
    from astrotransit.models.astronet_inference import _validate_model_contract

    class FakeTensor:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class FakeModel:
        inputs = [
            FakeTensor("wrong:0", (None, 2001, 1)),
            FakeTensor("local_view:0", (None, 201, 1)),
        ]
        outputs = [FakeTensor("out:0", (None, 1))]

    with pytest.raises(AstroNetInferenceError) as exc:
        _validate_model_contract(FakeModel())
    assert exc.value.code == "model_input_contract_mismatch"


def test_model_contract_validation_rejects_wrong_output_shape():
    from astrotransit.models.astronet_inference import _validate_model_contract

    class FakeTensor:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape

    class FakeModel:
        inputs = [
            FakeTensor("global_view:0", (None, 2001, 1)),
            FakeTensor("local_view:0", (None, 201, 1)),
        ]
        outputs = [FakeTensor("out:0", (None, 2))]

    with pytest.raises(AstroNetInferenceError) as exc:
        _validate_model_contract(FakeModel())
    assert exc.value.code == "model_output_contract_mismatch"


def test_real_checkpoint_hash_mismatch_fails_closed():
    # Uses real checkpoint path but wrong expected hash; must refuse to load.
    if not Path(DEFAULT_PHASE5_CHECKPOINT).exists():
        pytest.skip("Phase 5 checkpoint not present")
    with pytest.raises(AstroNetInferenceError) as exc:
        load_verified_astronet_model(DEFAULT_PHASE5_CHECKPOINT, expected_sha256="0" * 64)
    assert exc.value.code == "checkpoint_hash_mismatch"


@pytest.mark.slow
def test_real_checkpoint_load_smoke_inference_and_no_weight_updates():
    # Uses the actual verified Phase 5 checkpoint (no training, no official test data).
    model, metadata = load_verified_astronet_model(
        DEFAULT_PHASE5_CHECKPOINT, expected_sha256=PHASE5_BEST_CHECKPOINT_SHA256
    )
    assert metadata["checkpoint_sha256"] == PHASE5_BEST_CHECKPOINT_SHA256
    assert metadata["model_contract"]["input_shapes"]["global_view"] == [None, 2001, 1]
    assert metadata["model_contract"]["input_shapes"]["local_view"] == [None, 201, 1]
    assert metadata["model_contract"]["output_shape"] == [None, 1]

    service = AstroNetInferenceService(
        DEFAULT_PHASE5_CHECKPOINT, expected_sha256=PHASE5_BEST_CHECKPOINT_SHA256
    )
    assert service.model is not None
    assert set(EXPECTED_INPUTS.keys()) == {"global_view", "local_view"}

    before = [w.numpy().copy() for w in service.model.weights[:5]]
    result = _adapter_result(candidate_id="smoke-cand", kepid=42)
    out1 = service.predict_adapter_result(result)
    out2 = service.predict_adapter_result(result)
    after = [w.numpy().copy() for w in service.model.weights[:5]]

    for out in (out1, out2):
        assert isinstance(out, InferenceResult)
        assert out.status == "ok"
        assert out.candidate_id == "smoke-cand"
        assert out.kepid == 42
        assert out.score_name == "raw_sigmoid_output"
        assert out.checkpoint_sha256 == PHASE5_BEST_CHECKPOINT_SHA256
        assert out.adapter_config_hash == "abc123"
        assert np.isfinite(out.score)
        assert 0.0 <= out.score <= 1.0
        assert out.provenance["experimental"] is True
        assert out.provenance["scientifically_validated"] is False
        assert out.provenance["adapter_provenance"]["config_hash"] == "abc123"
        assert out.provenance["model_contract"]["input_shapes"]["global_view"] == [None, 2001, 1]
        assert out.provenance["model_contract"]["input_shapes"]["local_view"] == [None, 201, 1]

    assert out1.score == out2.score
    for b, a in zip(before, after, strict=True):
        assert np.array_equal(b, a)
    # Loaded with compile=False for inference only; no optimizer should be attached.
    assert getattr(service.model, "optimizer", None) is None
