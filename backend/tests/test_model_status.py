"""Phase 21 unified model-status contract tests.

Covers: independent reporting of the Phase 5 serving checkpoint and the
Phase 19A training-only experiment; missing/mismatched artifacts (temp
files only — real checkpoints are never touched); no fabricated threshold
or metrics; endpoint consistency across /health, /ready and /metrics;
status queries never load a model; and the Phase 19A checkpoint is never
passed to the serving inference service.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import analysis as analysis_service
from backend.app.services import model_status as status_service

SERVING_CONTENT = b"fake-phase5-serving-checkpoint"
BEST_CONTENT = b"fake-phase19a-best-checkpoint"
FINAL_CONTENT = b"fake-phase19a-final-checkpoint"


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _write_phase19a_metadata(dir_path: Path) -> None:
    metadata = {
        "status": "completed_experimental",
        "scientific_status": "EXPERIMENTAL_NOT_SCIENTIFIC_VALIDATION",
        "epochs_run": 10,
        "counts": {
            "combined": {
                "n_samples": 35,
                "n_kepids": 31,
                "splits": {
                    "train": {"n_samples": 24, "n_kepids": 21},
                    "val": {"n_samples": 3, "n_kepids": 3},
                    "test": {"n_samples": 8, "n_kepids": 7},
                },
            }
        },
    }
    (dir_path / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


@pytest.fixture()
def fake_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the status service at temp artifacts; reset singleton state."""
    serving = tmp_path / "serving" / "best_model.keras"
    serving.parent.mkdir(parents=True)
    serving.write_bytes(SERVING_CONTENT)

    training_dir = tmp_path / "phase19a"
    training_dir.mkdir()
    (training_dir / "best_model.keras").write_bytes(BEST_CONTENT)
    (training_dir / "final_model.keras").write_bytes(FINAL_CONTENT)
    _write_phase19a_metadata(training_dir)

    monkeypatch.setattr(status_service, "SERVING_CHECKPOINT_PATH", serving)
    monkeypatch.setattr(status_service, "SERVING_EXPECTED_SHA256", _sha(SERVING_CONTENT))
    monkeypatch.setattr(status_service, "PHASE19A_DIR", training_dir)
    monkeypatch.setattr(
        status_service, "PHASE19A_BEST_EXPECTED_SHA256", _sha(BEST_CONTENT)
    )
    monkeypatch.setattr(
        status_service, "PHASE19A_FINAL_EXPECTED_SHA256", _sha(FINAL_CONTENT)
    )
    monkeypatch.setattr(analysis_service, "_MODEL_SERVICE", None)
    monkeypatch.setattr(analysis_service, "_MODEL_LOAD_ERROR", None)
    # Ignore any stale hash cache entries from other tests/process state.
    status_service._HASH_CACHE.clear()
    return {"serving": serving, "training_dir": training_dir}


def _get_status():
    return status_service.get_model_status()


class TestServiceContract:
    def test_both_artifacts_reported_independently(self, fake_artifacts):
        status = _get_status()
        serving = status.serving_model
        training = status.training_experiment

        assert serving.artifact_role == "serving"
        assert serving.checkpoint_present is True
        assert serving.checkpoint_verified is True
        assert serving.checkpoint_sha256 == _sha(SERVING_CONTENT)
        assert serving.loaded is False
        # Present + verified, but no load attempted in this process:
        # loadability must be reported as unknown, not assumed.
        assert serving.loadable is None
        assert serving.load_state == "unknown_not_checked"
        assert serving.experimental is True
        assert serving.scientifically_validated is False
        assert serving.domain_validation_status == "not_domain_validated"
        assert "validation is pending" in serving.validation_note

        assert training.artifact_role == "training_experiment"
        assert training.directory_present is True
        assert training.metadata_present is True
        assert training.training_status == "completed_experimental"
        assert training.training_completed is True
        assert training.epochs_run == 10
        assert training.checkpoint_present is True
        assert training.checkpoint_verified is True
        assert training.final_checkpoint_verified is True
        assert training.n_samples == 35
        assert training.n_kepids == 31
        assert (training.train_samples, training.train_kepids) == (24, 21)
        assert (training.val_samples, training.val_kepids) == (3, 3)
        assert (training.test_samples, training.test_kepids) == (8, 7)
        # Training-only: never loaded, never served, no threshold.
        assert training.loaded is False
        assert training.served is False
        assert training.threshold_selected is False
        assert training.threshold is None
        assert training.scientifically_validated is False
        assert training.domain_validation_status == "not_domain_validated"

    def test_serving_loaded_state_is_reported_when_loaded(self, fake_artifacts):
        status = status_service.get_model_status(
            loaded_state={
                "loaded": True,
                "load_error": None,
                "loaded_checkpoint_sha256": _sha(SERVING_CONTENT),
            }
        )
        serving = status.serving_model
        assert serving.loaded is True
        assert serving.loadable is True
        assert serving.load_state == "loaded"

    def test_serving_load_failed_state(self, fake_artifacts):
        status = status_service.get_model_status(
            loaded_state={
                "loaded": False,
                "load_error": {"code": "load_failure", "message": "boom"},
                "loaded_checkpoint_sha256": None,
            }
        )
        serving = status.serving_model
        assert serving.loaded is False
        assert serving.loadable is False
        assert serving.load_state == "load_failed"
        assert serving.load_error["message"] == "boom"


class TestMissingAndMismatchedArtifacts:
    def test_missing_phase5_checkpoint(self, fake_artifacts, monkeypatch):
        missing = fake_artifacts["serving"].parent / "does_not_exist.keras"
        monkeypatch.setattr(status_service, "SERVING_CHECKPOINT_PATH", missing)
        status_service._HASH_CACHE.clear()
        serving = _get_status().serving_model
        assert serving.checkpoint_present is False
        assert serving.checkpoint_sha256 is None
        assert serving.checkpoint_verified is False
        assert serving.loaded is False
        assert serving.loadable is False
        assert serving.load_state == "blocked_unverified_checkpoint"

    def test_phase5_hash_mismatch(self, fake_artifacts, monkeypatch):
        monkeypatch.setattr(status_service, "SERVING_EXPECTED_SHA256", "0" * 64)
        serving = _get_status().serving_model
        assert serving.checkpoint_present is True
        assert serving.checkpoint_sha256 == _sha(SERVING_CONTENT)
        assert serving.checkpoint_verified is False
        assert serving.loadable is False
        assert serving.load_state == "blocked_unverified_checkpoint"

    def test_missing_phase19a_artifact(self, fake_artifacts, monkeypatch):
        monkeypatch.setattr(
            status_service, "PHASE19A_DIR", fake_artifacts["training_dir"].parent / "absent"
        )
        training = _get_status().training_experiment
        assert training.directory_present is False
        assert training.metadata_present is False
        assert training.training_status is None
        assert training.training_completed is False
        assert training.checkpoint_present is False
        assert training.checkpoint_verified is False
        assert training.n_samples is None
        assert training.n_kepids is None
        assert training.train_samples is None
        assert training.loaded is False
        assert training.served is False

    def test_phase19a_hash_mismatch_still_not_served(self, fake_artifacts, monkeypatch):
        monkeypatch.setattr(status_service, "PHASE19A_BEST_EXPECTED_SHA256", "f" * 64)
        training = _get_status().training_experiment
        assert training.training_completed is True
        assert training.checkpoint_present is True
        assert training.checkpoint_verified is False
        assert training.loaded is False
        assert training.served is False
        assert training.threshold is None


class TestEndpointConsistency:
    def test_health_ready_metrics_agree(self, fake_artifacts):
        client = TestClient(app)
        health = client.get("/api/v1/health").json()
        ready = client.get("/api/v1/ready").json()
        metrics = client.get("/api/v1/metrics").json()

        # Identical authoritative contract on all three endpoints.
        assert health["model_status"] == ready["model_status"] == metrics["model_status"]
        serving = health["model_status"]["serving_model"]
        training = health["model_status"]["training_experiment"]

        # Health = process health; model_loaded mirrors serving loaded fact.
        assert health["status"] == "ok"
        assert health["pipeline_available"] is True
        assert health["model_loaded"] is serving["loaded"] is False
        assert health["model_version"] == serving["model_name"]

        # Ready: verified serving dependency, honestly not-yet-loaded.
        assert ready["status"] == "ok"
        assert ready["model_loadable"] is False  # not loaded => not verified loadable
        assert ready["model_checkpoint_sha256"] == _sha(SERVING_CONTENT)
        assert any("not yet" in note and "loaded" in note for note in ready["notes"])
        assert any("Phase 19A" in note and "not served" in note for note in ready["notes"])

        # Metrics: no fabricated threshold/performance, never "untrained".
        assert metrics["status"] == "experimental_not_domain_validated"
        assert metrics["model_version"] == status_service.SERVING_RUN_ID
        assert metrics["threshold"] is None
        assert metrics["accuracy"] is None
        assert metrics["precision"] is None
        assert metrics["recall"] is None
        assert metrics["f1_score"] is None
        assert metrics["roc_auc"] is None
        assert metrics["pr_auc"] is None
        assert metrics["confusion_matrix"] is None
        assert metrics["roc_curve"] is None
        assert metrics["pr_curve"] is None
        assert "untrained" not in json.dumps(metrics).lower()

        assert training["training_completed"] is True
        assert training["served"] is False

    def test_status_queries_do_not_load_model(self, fake_artifacts):
        client = TestClient(app)
        client.get("/api/v1/health")
        client.get("/api/v1/ready")
        client.get("/api/v1/metrics")
        assert analysis_service._MODEL_SERVICE is None

    def test_ready_degraded_when_serving_checkpoint_missing(
        self, fake_artifacts, monkeypatch
    ):
        monkeypatch.setattr(
            status_service,
            "SERVING_CHECKPOINT_PATH",
            fake_artifacts["serving"].parent / "absent.keras",
        )
        status_service._HASH_CACHE.clear()
        client = TestClient(app)
        ready = client.get("/api/v1/ready").json()
        health = client.get("/api/v1/health").json()
        # Process stays healthy; readiness reports the missing dependency.
        assert health["status"] == "ok"
        assert ready["status"] == "degraded"
        assert ready["model_loadable"] is False
        assert health["model_status"]["serving_model"]["checkpoint_present"] is False


class TestPhase19ANeverServed:
    def test_serving_service_never_receives_phase19a_checkpoint(
        self, fake_artifacts, monkeypatch
    ):
        captured: dict[str, object] = {}

        class FakeInferenceService:
            def __init__(self, checkpoint_path, expected_sha256=None):
                captured["checkpoint_path"] = checkpoint_path
                captured["expected_sha256"] = expected_sha256
                self.model_metadata = {"checkpoint_sha256": expected_sha256}

        monkeypatch.setattr(analysis_service, "AstroNetInferenceService", FakeInferenceService)
        service = analysis_service.get_model_service()
        assert isinstance(service, FakeInferenceService)
        # Phase 22: loader and status service share one resolver, so the
        # loader receives exactly the configured serving checkpoint (here
        # the fixture's fake Phase 5 file) — and never the Phase 19A file.
        assert captured["checkpoint_path"] == fake_artifacts["serving"]
        assert captured["checkpoint_path"] != fake_artifacts["training_dir"] / "best_model.keras"

    def test_legacy_get_model_status_never_loads(self, fake_artifacts):
        legacy = analysis_service.get_model_status()
        assert analysis_service._MODEL_SERVICE is None
        # Honest: not loaded in this process => not (yet) verified loadable.
        assert legacy["model_loadable"] is False
        assert legacy["error"] is None


class TestRealArtifactsUnchangedShape:
    def test_default_status_reports_real_counts_if_present(self):
        # Uses the real on-disk artifacts (read-only). If the frozen Phase 19A
        # directory exists, its metadata must surface; never assert presence
        # of files that a clean checkout might lack beyond the counts shape.
        status = status_service.get_model_status(
            loaded_state={"loaded": False, "load_error": None, "loaded_checkpoint_sha256": None}
        )
        training = status.training_experiment
        if training.metadata_present:
            assert training.training_completed is True
            assert training.n_samples == 35
            assert training.n_kepids == 31
            assert training.served is False
            assert training.loaded is False
            assert training.threshold is None
