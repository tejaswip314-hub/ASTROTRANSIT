"""Phase 23B public portfolio demo-mode tests.

When ``ASTROTRANSIT_PUBLIC_DEMO_MODE=true`` the unauthenticated public
deployment must fail closed: FITS uploads, analysis/BLS, target jobs, MAST
queries/retrieval, CNN loading, and stored-result retrieval are disabled
at the middleware, route, and service layers with a consistent structured
HTTP 403, while health/readiness/metrics and read-only metadata stay
available. Development mode (the code default, ``false``) is unchanged.

No real checkpoint is loaded: checkpoint tests use temp files only, and
service-layer execution tests assert the guard raises before any work.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import load_settings, settings
from backend.app.core.public_demo import (
    PUBLIC_DEMO_MODE_ERROR_TYPE,
    PublicDemoModeDisabled,
)
from backend.app.main import app
from backend.app.services import analysis as analysis_service
from backend.app.services import model_status as status_service
from backend.app.services import target_retrieval as retrieval_service

ROOT = Path(__file__).resolve().parents[2]


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _assert_public_demo_403(response) -> dict:
    assert response.status_code == 403, response.text
    body = response.json()
    assert body["error_type"] == PUBLIC_DEMO_MODE_ERROR_TYPE
    assert isinstance(body["detail"], str) and "public demo mode" in body["detail"]
    assert body["context"]["public_demo_mode"] is True
    return body


@pytest.fixture()
def preserve_stores():
    jobs_snapshot = dict(retrieval_service._JOBS)
    analyses_snapshot = dict(analysis_service._ANALYSES)
    by_input_snapshot = dict(analysis_service._ANALYSIS_BY_INPUT)
    yield
    retrieval_service._JOBS.clear()
    retrieval_service._JOBS.update(jobs_snapshot)
    analysis_service._ANALYSES.clear()
    analysis_service._ANALYSES.update(analyses_snapshot)
    analysis_service._ANALYSIS_BY_INPUT.clear()
    analysis_service._ANALYSIS_BY_INPUT.update(by_input_snapshot)


@pytest.fixture()
def public_mode(monkeypatch: pytest.MonkeyPatch, preserve_stores):
    monkeypatch.setattr(settings, "public_demo_mode", True)
    # Even with MAST retrieval otherwise enabled, public demo must win.
    monkeypatch.setattr(settings, "mast_public_retrieval_enabled", True)
    yield


@pytest.fixture()
def clean_model_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(analysis_service, "_MODEL_SERVICE", None)
    monkeypatch.setattr(analysis_service, "_MODEL_LOAD_ERROR", None)
    monkeypatch.setattr(settings, "serving_checkpoint_path", None)
    monkeypatch.setattr(settings, "serving_checkpoint_sha256", None)
    status_service._HASH_CACHE.clear()
    yield
    status_service._HASH_CACHE.clear()


class TestPublicDemoConfigParsing:
    def test_default_is_dev_mode(self):
        assert load_settings(env={}).public_demo_mode is False

    def test_env_true_and_false_parse(self):
        assert load_settings(env={"ASTROTRANSIT_PUBLIC_DEMO_MODE": "true"}).public_demo_mode
        assert load_settings(env={"ASTROTRANSIT_PUBLIC_DEMO_MODE": "1"}).public_demo_mode
        assert not load_settings(env={"ASTROTRANSIT_PUBLIC_DEMO_MODE": "false"}).public_demo_mode

    def test_invalid_bool_fails_fast(self):
        with pytest.raises(ValueError):
            load_settings(env={"ASTROTRANSIT_PUBLIC_DEMO_MODE": "maybe"})


class TestPublicEndpointsRemainAvailable:
    def test_health_ready_metrics_public(self, public_mode):
        client = TestClient(app)
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["public_demo_mode"] is True
        assert "model_status" in health.json()

        ready = client.get("/api/v1/ready")
        assert ready.status_code == 200
        assert ready.json()["public_demo_mode"] is True
        assert ready.json()["model_status"] == health.json()["model_status"]

        metrics = client.get("/api/v1/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["model_status"] == health.json()["model_status"]
        assert metrics.json()["threshold"] is None

    def test_readonly_metadata_public(self, public_mode):
        client = TestClient(app)
        assert client.get("/api/v1/datasets/info").status_code == 200
        candidates = client.get("/api/v1/candidates")
        assert candidates.status_code == 200
        assert isinstance(candidates.json(), list)


class TestExecutionBlockedInPublicMode:
    def test_upload_blocked_403(self, public_mode):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/analysis/fits",
            files={"file": ("small.fits", b"not a fits file", "application/octet-stream")},
            data={"kepid": "1234567"},
        )
        _assert_public_demo_403(response)

    def test_predict_blocked_403_not_503(self, public_mode):
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/predict",
            files={"file": ("small.fits", b"x", "application/octet-stream")},
        )
        _assert_public_demo_403(response)

    def test_sync_target_analysis_blocked_and_no_mast_call(self, public_mode, monkeypatch):
        calls = []

        def spy_availability(kepid):
            calls.append(kepid)
            raise AssertionError("MAST must not be queried in public demo mode")

        monkeypatch.setattr(retrieval_service, "_availability_from_mast", spy_availability)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/v1/analysis/targets/10748393")
        _assert_public_demo_403(response)
        assert calls == []

    def test_job_creation_blocked_and_creates_nothing(self, public_mode, preserve_stores):
        before = dict(retrieval_service._JOBS)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/v1/analysis/targets/10748393/jobs")
        _assert_public_demo_403(response)
        assert dict(retrieval_service._JOBS) == before

    def test_mast_availability_and_search_blocked(self, public_mode, monkeypatch):
        def boom(*_a, **_k):
            raise AssertionError("MAST must not be queried in public demo mode")

        monkeypatch.setattr(retrieval_service, "_availability_from_mast", boom)
        client = TestClient(app, raise_server_exceptions=False)
        _assert_public_demo_403(client.get("/api/v1/targets/10748393/availability"))
        _assert_public_demo_403(client.get("/api/v1/targets/search", params={"query": "10748393"}))

    def test_stored_analysis_and_job_retrieval_blocked(self, public_mode, preserve_stores):
        analysis_service._ANALYSES["seeded-analysis"] = {
            "analysis_id": "seeded-analysis",
            "candidates": [{"candidate_id": "cand-1"}],
        }
        retrieval_service._JOBS["seeded-job"] = {
            "job_id": "seeded-job",
            "kepid": 10748393,
            "status": "completed",
            "stage": "completed",
            "detail": {},
            "error": None,
            "result": None,
        }
        client = TestClient(app, raise_server_exceptions=False)
        _assert_public_demo_403(client.get("/api/v1/analysis/seeded-analysis"))
        _assert_public_demo_403(
            client.get("/api/v1/analysis/seeded-analysis/candidates/cand-1")
        )
        _assert_public_demo_403(client.get("/api/v1/analysis/targets/jobs/seeded-job"))


class TestServiceLayerFailClosed:
    """Direct service calls (indirect bypass attempts) must also fail."""

    def test_run_fits_analysis_raises(self, public_mode):
        with pytest.raises(PublicDemoModeDisabled):
            analysis_service.run_fits_analysis(
                filename="x.fits", content=b"data", kepid=1234567
            )

    def test_run_multi_fits_analysis_raises(self, public_mode):
        with pytest.raises(PublicDemoModeDisabled):
            analysis_service.run_multi_fits_analysis(
                files=[{"filename": "x.fits", "content": b"data"}], kepid=1234567
            )

    def test_get_model_service_raises_without_loading(self, public_mode, clean_model_state):
        with pytest.raises(PublicDemoModeDisabled):
            analysis_service.get_model_service()
        assert analysis_service._MODEL_SERVICE is None

    def test_get_analysis_raises(self, public_mode):
        with pytest.raises(PublicDemoModeDisabled):
            analysis_service.get_analysis("anything")

    def test_target_services_raise(self, public_mode):
        with pytest.raises(PublicDemoModeDisabled):
            retrieval_service.search_targets("10748393")
        with pytest.raises(PublicDemoModeDisabled):
            retrieval_service.get_target_availability(10748393)
        with pytest.raises(PublicDemoModeDisabled):
            retrieval_service.retrieve_target_files(10748393)
        with pytest.raises(PublicDemoModeDisabled):
            retrieval_service.run_target_analysis(kepid=10748393)
        with pytest.raises(PublicDemoModeDisabled):
            retrieval_service.start_target_analysis_job(kepid=10748393)
        with pytest.raises(PublicDemoModeDisabled):
            retrieval_service.get_target_analysis_job("anything")


class TestDevModeUnchanged:
    def test_predict_still_503_in_dev(self, monkeypatch):
        monkeypatch.setattr(settings, "public_demo_mode", False)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/predict",
            files={"file": ("small.fits", b"x", "application/octet-stream")},
        )
        assert response.status_code == 503
        assert response.json()["error_type"] == "model_unavailable"

    def test_small_upload_reaches_validation_in_dev(self, monkeypatch):
        monkeypatch.setattr(settings, "public_demo_mode", False)
        monkeypatch.setattr(settings, "max_upload_bytes", 1024 * 1024)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/analysis/fits",
            files={"file": ("small.fits", b"not a fits file", "application/octet-stream")},
            data={"kepid": "1234567"},
        )
        # Reaches FITS validation (400), not the public-demo gate (403).
        assert response.status_code == 400
        assert response.json()["error_type"] != PUBLIC_DEMO_MODE_ERROR_TYPE

    def test_job_creation_202_in_dev(self, monkeypatch, preserve_stores):
        monkeypatch.setattr(settings, "public_demo_mode", False)
        monkeypatch.setattr(settings, "mast_public_retrieval_enabled", True)

        def instant_run(*, kepid, quarters=None, stage_callback=None):
            return {
                "analysis_id": "test-analysis",
                "kepid": int(kepid),
                "status": "completed",
                "message": "ok",
                "retrieval": {
                    "kepid": int(kepid),
                    "status": "ok",
                    "selected_quarters": [],
                    "files": [],
                    "failures": [],
                    "coverage_status": "complete",
                },
                "files": [],
                "analysis": None,
                "analyses": [],
            }

        monkeypatch.setattr(retrieval_service, "run_target_analysis", instant_run)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/v1/analysis/targets/10748393/jobs")
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        deadline = time.time() + 10
        job = None
        while time.time() < deadline:
            job = retrieval_service.get_target_analysis_job(job_id)
            if job and job["status"] == "completed":
                break
            time.sleep(0.02)
        assert job is not None and job["status"] == "completed"


class TestCheckpointFailClosedInPublicMode:
    def test_absent_checkpoint_public_ready_degraded(
        self, public_mode, tmp_path, clean_model_state, monkeypatch
    ):
        missing = tmp_path / "absent" / "best_model.keras"
        monkeypatch.setattr(settings, "serving_checkpoint_path", str(missing))
        client = TestClient(app)
        health = client.get("/api/v1/health")
        ready = client.get("/api/v1/ready")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["public_demo_mode"] is True
        serving = health.json()["model_status"]["serving_model"]
        assert serving["checkpoint_present"] is False
        assert serving["checkpoint_verified"] is False
        assert serving["loadable"] is False
        assert serving["load_state"] == "blocked_unverified_checkpoint"
        assert ready.status_code == 200
        assert ready.json()["status"] == "degraded"

    def test_hash_mismatch_public_fails_closed(
        self, public_mode, tmp_path, clean_model_state, monkeypatch
    ):
        checkpoint = tmp_path / "best_model.keras"
        checkpoint.write_bytes(b"provisioned-phase5")
        monkeypatch.setattr(settings, "serving_checkpoint_path", str(checkpoint))
        monkeypatch.setattr(settings, "serving_checkpoint_sha256", "0" * 64)
        serving = status_service.get_model_status().serving_model
        assert serving.checkpoint_present is True
        assert serving.checkpoint_verified is False
        assert serving.loadable is False
        client = TestClient(app)
        ready = client.get("/api/v1/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "degraded"
        assert any("does not match" in note for note in ready.json()["notes"])
        assert _sha(b"provisioned-phase5") != "0" * 64


class TestDeploymentDocsReferencePublicMode:
    def test_env_example_and_deployment_md_cover_var(self):
        env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        assert "ASTROTRANSIT_PUBLIC_DEMO_MODE" in env_example
        deployment = (ROOT / "DEPLOYMENT.md").read_text(encoding="utf-8")
        assert "ASTROTRANSIT_PUBLIC_DEMO_MODE=true" in deployment
        assert "VITE_API_BASE_URL=https://<render-service>.onrender.com/api/v1" in deployment
        assert "uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --workers 1" in deployment
