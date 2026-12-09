from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_module():
    path = Path(__file__).resolve().parents[2] / "scripts" / "phase19a_train.py"
    spec = importlib.util.spec_from_file_location("phase19a_train", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_module()
COLUMNS = [
    "sample_id",
    "candidate_id",
    "kepid",
    "label",
    "split",
    "included_in_supervised_arrays",
    "label_eligible",
    "label_reason",
    "d011_outcome",
    "d011_period_relation",
    "dataset_id",
    "bls_period_days",
    "bls_epoch_bkjd",
    "bls_duration_hours",
]


def _row(sample_id, kepid, label, split, **over):
    row = {
        "sample_id": sample_id,
        "candidate_id": f"cand-{sample_id}",
        "kepid": kepid,
        "label": label,
        "split": split,
        "included_in_supervised_arrays": "True",
        "label_eligible": "True",
        "label_reason": "eligible",
        "d011_outcome": "matched",
        "d011_period_relation": "P",
        "dataset_id": "test-ds",
        "bls_period_days": 10.0,
        "bls_epoch_bkjd": 50.0,
        "bls_duration_hours": 4.8,
    }
    row.update(over)
    return row


def _write_ds(root: Path, rows) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        root / "supervised_samples_metadata.csv", index=False
    )
    return root


def _valid_pair(tmp_path: Path):
    p17 = _write_ds(
        tmp_path / "p17",
        [
            _row("s1", 100, 1, "train"),
            _row("s2", 200, 0, "val"),
            _row("s3", 300, 1, "test"),
        ],
    )
    p18 = _write_ds(tmp_path / "p18", [_row("s4", 400, 0, "train")])
    return p17, p18


def test_load_supervised_rows_counts(tmp_path: Path):
    p17, p18 = _valid_pair(tmp_path)
    rows, counts = M.load_supervised_rows(p17, p18)
    assert len(rows) == 4
    assert counts["combined"]["n_samples"] == 4
    assert counts["combined"]["n_kepids"] == 4
    assert counts["combined"]["splits"]["train"]["n_pos_samples"] == 1
    assert counts["combined"]["splits"]["train"]["n_neg_samples"] == 1
    assert counts["phase17"]["splits"]["val"]["n_neg_kepids"] == 1


def test_load_supervised_rows_rejects_d014(tmp_path: Path):
    p17, p18 = _valid_pair(tmp_path)
    bad = _row("sbad", 500, 1, "train", label_reason=M.D014_REASON)
    _write_ds(p18, [_row("s4", 400, 0, "train"), bad])
    with pytest.raises(M.Phase19AError, match="D-014"):
        M.load_supervised_rows(p17, p18)


def test_load_supervised_rows_rejects_matched_2p(tmp_path: Path):
    p17, p18 = _valid_pair(tmp_path)
    bad = _row("sbad", 500, 1, "train", d011_period_relation="2P")
    _write_ds(p18, [_row("s4", 400, 0, "train"), bad])
    with pytest.raises(M.Phase19AError, match="D-014"):
        M.load_supervised_rows(p17, p18)


def test_load_supervised_rows_rejects_kepid_across_splits(tmp_path: Path):
    p17, p18 = _valid_pair(tmp_path)
    _write_ds(p18, [_row("s4", 100, 0, "val")])
    with pytest.raises(M.Phase19AError, match="multiple splits"):
        M.load_supervised_rows(p17, p18)


def _synthetic_inputs(duration_hours=4.8):
    t = np.linspace(0.0, 100.0, 5000)
    phase = ((t - 50.0 + 5.0) % 10.0) - 5.0
    flux = np.ones_like(t)
    flux[np.abs(phase) < 0.1] = 0.99
    return {
        "combined_time_bkjd": t,
        "combined_flux": flux,
        "period_days": 10.0,
        "epoch_bkjd": 50.0,
        "duration_hours": duration_hours,
        "source": "synthetic-test",
    }


def _adapter_row():
    return {
        "phase": "phase17",
        "dataset_id": "test-ds",
        "sample_id": "s1",
        "candidate_id": "cand-s1",
        "kepid": 100,
        "label": 1,
        "split": "train",
    }


def test_build_adapter_dataset_success_shapes():
    arrays, diagnostics, failures = M.build_adapter_dataset(
        [_adapter_row()], lambda row: _synthetic_inputs()
    )
    assert failures == []
    assert len(diagnostics) == 1
    assert arrays["train"]["global_view"].shape == (1, 2001, 1)
    assert arrays["train"]["local_view"].shape == (1, 201, 1)
    assert np.all(np.isfinite(arrays["train"]["global_view"]))


def test_build_adapter_dataset_fail_closed():
    arrays, diagnostics, failures = M.build_adapter_dataset(
        [_adapter_row()], lambda row: _synthetic_inputs(duration_hours=24.0 * 20.0)
    )
    assert diagnostics == []
    assert len(failures) == 1
    assert failures[0]["status"] == "failed"
    assert arrays["train"]["global_view"].shape == (0, 2001, 1)


def test_balanced_class_weights_train_only():
    y = np.array([1.0] * 17 + [0.0] * 7, dtype=np.float32)
    w = M.balanced_class_weights(y)
    assert w[1] == pytest.approx(24 / (2 * 17))
    assert w[0] == pytest.approx(24 / (2 * 7))


# --- Phase 20: no runtime dependency on external/astronet_tf2 ---------------


def _script_text() -> str:
    path = Path(__file__).resolve().parents[2] / "scripts" / "phase19a_train.py"
    return path.read_text(encoding="utf-8")


def test_script_has_no_external_runtime_dependency():
    text = _script_text()
    assert "from astronet_tf2" not in text
    assert "import astronet_tf2" not in text
    assert "astronet_tf2.models" not in text
    assert "EXTERNAL_SRC" not in text
    assert "sys.path" not in text
    assert "EXTERNAL_MODEL_CONFIG" not in text
    assert "load_model(" not in text  # external checkpoint is never loaded
    assert not hasattr(M, "EXTERNAL_SRC")
    assert not hasattr(M, "EXTERNAL_MODEL_CONFIG")
    # The ASTROTRANSIT-owned implementation/config are used instead.
    assert "astrotransit.models.astronet_architecture" in text
    assert "astronet_inspired_model.yaml" in text
    assert M.ASTRONET_ARCH_CONFIG.is_file()


def test_phase19a_builder_uses_astrotransit_owned_implementation():
    tf = pytest.importorskip("tensorflow")
    import sys

    before = {name for name in sys.modules if name.startswith("astronet_tf2")}
    built = M.build_fresh_dual_branch_model(seed=42, learning_rate=2e-4)
    try:
        assert built["builder"] == (
            "astrotransit.models.astronet_architecture.build_dual_branch_cnn"
        )
        assert Path(built["config_path"]).as_posix().endswith(
            "config/astronet_inspired_model.yaml"
        )
        assert built["config"]["name"] == "astrotransit_astronet_inspired_two_branch"
        assert built["n_params"] == 9_940_193
        assert [i["name"] for i in built["inputs"]] == ["global_view", "local_view"]
        assert built["initial_weights_sha256"]
    finally:
        tf.keras.backend.clear_session()
    after = {name for name in sys.modules if name.startswith("astronet_tf2")}
    assert after == before  # building added no external-package module


def test_external_checkpoint_absent_recorded_not_verified(tmp_path: Path):
    missing = tmp_path / "phase5" / "best_model.keras"
    record = M.record_external_checkpoint_before(
        missing, expected_sha256="a" * 64
    )
    assert record["status"] == "not_present_locally"
    assert record["present"] is False
    assert record["verified"] is False  # absent is never reported verified
    assert record["sha256_before"] is None  # no fabricated hash
    assert record["sha256_after"] is None
    assert record["expected_phase5_sha256"] == "a" * 64  # provenance preserved
    assert record["loaded_for_initialization"] is False
    assert record["external_checkpoint_loaded"] is False

    after = M.verify_external_checkpoint_after(record, missing)
    assert after["status"] == "not_present_locally"
    assert after["verified"] is False
    assert after["sha256_before"] is None
    assert after["sha256_after"] is None
    assert after["external_checkpoint_loaded"] is False


def test_external_checkpoint_present_verified(tmp_path: Path):
    checkpoint = tmp_path / "best_model.keras"
    checkpoint.write_bytes(b"synthetic-checkpoint-bytes")
    expected = M.sha256_file(checkpoint)
    record = M.record_external_checkpoint_before(checkpoint, expected_sha256=expected)
    assert record["status"] == "present_verified"
    assert record["present"] is True
    assert record["verified"] is True
    assert record["sha256_before"] == expected
    assert record["loaded_for_initialization"] is False

    after = M.verify_external_checkpoint_after(record, checkpoint)
    assert after["status"] == "present_verified"
    assert after["verified"] is True
    assert after["sha256_after"] == expected
    assert after["external_checkpoint_loaded"] is False


def test_external_checkpoint_mismatch_fails_closed(tmp_path: Path):
    checkpoint = tmp_path / "best_model.keras"
    checkpoint.write_bytes(b"synthetic-checkpoint-bytes")
    with pytest.raises(M.Phase19AError, match="hash differs"):
        M.record_external_checkpoint_before(checkpoint, expected_sha256="0" * 64)

    expected = M.sha256_file(checkpoint)
    record = M.record_external_checkpoint_before(checkpoint, expected_sha256=expected)
    checkpoint.write_bytes(b"tampered-after-record")
    with pytest.raises(M.Phase19AError, match="changed during run"):
        M.verify_external_checkpoint_after(record, checkpoint)


