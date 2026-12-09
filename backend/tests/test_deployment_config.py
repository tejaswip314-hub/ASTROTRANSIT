"""Phase 22 deployment configuration tests.

Covers environment parsing/validation, env-provisioned Phase 5 checkpoint
resolution (absent/valid/mismatch), production routing configuration
(Compose/nginx/Dockerfiles), CORS allowlist behavior, pre-buffering upload
limits, and bounded async job concurrency. Temp files only — real
checkpoints are never touched; Docker itself is not required here.
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from backend.app.core.config import Settings, load_settings, settings
from backend.app.main import app
from backend.app.services import analysis as analysis_service
from backend.app.services import model_status as status_service
from backend.app.services import target_retrieval as retrieval_service

ROOT = Path(__file__).resolve().parents[2]


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


@pytest.fixture()
def clean_model_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(analysis_service, "_MODEL_SERVICE", None)
    monkeypatch.setattr(analysis_service, "_MODEL_LOAD_ERROR", None)
    monkeypatch.setattr(settings, "serving_checkpoint_path", None)
    monkeypatch.setattr(settings, "serving_checkpoint_sha256", None)
    status_service._HASH_CACHE.clear()
    yield
    status_service._HASH_CACHE.clear()


class TestEnvParsing:
    def test_defaults_without_env(self):
        loaded = load_settings(env={})
        assert loaded.max_upload_bytes == 50 * 1024 * 1024
        assert loaded.log_level == "INFO"
        assert "http://localhost:3000" in loaded.cors_origins
        assert loaded.serving_checkpoint_path is None
        assert loaded.serving_checkpoint_sha256 is None
        assert loaded.max_active_target_jobs == 2

    def test_valid_overrides(self):
        loaded = load_settings(
            env={
                "ASTROTRANSIT_CORS_ORIGINS": "https://staging.example.org, http://localhost:8080",
                "ASTROTRANSIT_LOG_LEVEL": "debug",
                "ASTROTRANSIT_MAX_UPLOAD_BYTES": "1048576",
                "ASTROTRANSIT_MAST_RETRIEVAL_ENABLED": "false",
                "ASTROTRANSIT_SERVING_CHECKPOINT": "/models/phase5/best_model.keras",
                "ASTROTRANSIT_SERVING_CHECKPOINT_SHA256": "A" * 64,
                "ASTROTRANSIT_MAX_ACTIVE_TARGET_JOBS": "3",
            }
        )
        assert loaded.cors_origins == [
            "https://staging.example.org",
            "http://localhost:8080",
        ]
        assert loaded.log_level == "DEBUG"
        assert loaded.max_upload_bytes == 1048576
        assert loaded.mast_public_retrieval_enabled is False
        assert loaded.serving_checkpoint_path == "/models/phase5/best_model.keras"
        assert loaded.serving_checkpoint_sha256 == "a" * 64
        assert loaded.max_active_target_jobs == 3

    @pytest.mark.parametrize(
        "env",
        [
            {"ASTROTRANSIT_MAX_UPLOAD_BYTES": "not-a-number"},
            {"ASTROTRANSIT_MAX_UPLOAD_BYTES": "0"},
            {"ASTROTRANSIT_MAST_RETRIEVAL_ENABLED": "maybe"},
            {"ASTROTRANSIT_CORS_ORIGINS": "*"},
            {"ASTROTRANSIT_CORS_ORIGINS": "https://*.example.org"},
            {"ASTROTRANSIT_CORS_ORIGINS": "not-a-url"},
            {"ASTROTRANSIT_LOG_LEVEL": "VERBOSE"},
            {"ASTROTRANSIT_SERVING_CHECKPOINT_SHA256": "xyz"},
            {"ASTROTRANSIT_MAX_ACTIVE_TARGET_JOBS": "0"},
            {"ASTROTRANSIT_MAST_DOWNLOAD_TIMEOUT_S": "-5"},
        ],
    )
    def test_invalid_values_fail_fast(self, env):
        with pytest.raises(ValueError):
            load_settings(env=env)

    def test_settings_model_rejects_wildcard_directly(self):
        with pytest.raises(ValueError):
            Settings(cors_origins=["*"])


class TestEnvCheckpointProvisioning:
    def test_absent_checkpoint_reported_honestly(self, tmp_path, clean_model_state, monkeypatch):
        missing = tmp_path / "absent" / "best_model.keras"
        monkeypatch.setattr(settings, "serving_checkpoint_path", str(missing))
        serving = status_service.get_model_status().serving_model
        assert serving.checkpoint_present is False
        assert serving.checkpoint_verified is False
        assert serving.loadable is False
        assert serving.load_state == "blocked_unverified_checkpoint"
        assert serving.scientifically_validated is False

        client = TestClient(app)
        health = client.get("/api/v1/health").json()
        ready = client.get("/api/v1/ready").json()
        metrics = client.get("/api/v1/metrics").json()
        # Process healthy, readiness degraded, metrics still Phase 21 shaped.
        assert health["status"] == "ok"
        assert health["model_status"]["serving_model"]["checkpoint_present"] is False
        assert ready["status"] == "degraded"
        assert ready["model_status"] == health["model_status"] == metrics["model_status"]
        assert metrics["status"] == "experimental_not_domain_validated"
        assert metrics["threshold"] is None
        assert any("not present" in note for note in ready["notes"])

    def test_valid_env_provisioned_checkpoint(self, tmp_path, clean_model_state, monkeypatch):
        checkpoint = tmp_path / "best_model.keras"
        checkpoint.write_bytes(b"provisioned-phase5")
        monkeypatch.setattr(settings, "serving_checkpoint_path", str(checkpoint))
        monkeypatch.setattr(settings, "serving_checkpoint_sha256", _sha(b"provisioned-phase5"))
        serving = status_service.get_model_status().serving_model
        assert serving.checkpoint_present is True
        assert serving.checkpoint_verified is True
        assert serving.load_state == "unknown_not_checked"

        client = TestClient(app)
        assert client.get("/api/v1/ready").json()["status"] == "ok"

    def test_env_hash_mismatch_fails_closed(self, tmp_path, clean_model_state, monkeypatch):
        checkpoint = tmp_path / "best_model.keras"
        checkpoint.write_bytes(b"provisioned-phase5")
        monkeypatch.setattr(settings, "serving_checkpoint_path", str(checkpoint))
        monkeypatch.setattr(settings, "serving_checkpoint_sha256", "0" * 64)
        serving = status_service.get_model_status().serving_model
        assert serving.checkpoint_present is True
        assert serving.checkpoint_verified is False
        assert serving.loadable is False

        client = TestClient(app)
        ready = client.get("/api/v1/ready").json()
        assert ready["status"] == "degraded"
        assert any("does not match" in note for note in ready["notes"])


class TestCorsAllowlist:
    def test_allowed_origin_echoed_and_unknown_rejected(self):
        client = TestClient(app, raise_server_exceptions=False)
        allowed = client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"

        denied = client.options(
            "/api/v1/health",
            headers={
                "Origin": "http://untrusted.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in denied.headers


class TestUploadLimit:
    def test_oversized_upload_rejected_before_processing(
        self, clean_model_state, monkeypatch
    ):
        monkeypatch.setattr(settings, "max_upload_bytes", 1024)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/analysis/fits",
            files={"file": ("big.fits", b"x" * 300_000, "application/octet-stream")},
            data={"kepid": "1234567"},
        )
        assert response.status_code == 413
        body = response.json()
        assert body["error_type"] == "upload_too_large"
        assert body["context"]["max_upload_bytes"] == 1024

    def test_small_upload_passes_size_gate(self, clean_model_state, monkeypatch):
        monkeypatch.setattr(settings, "max_upload_bytes", 1024 * 1024)
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/analysis/fits",
            files={"file": ("small.fits", b"not a fits file", "application/octet-stream")},
            data={"kepid": "1234567"},
        )
        # Reaches FITS validation (400) rather than the size gate (413).
        assert response.status_code == 400
        assert response.json()["error_type"] != "upload_too_large"


class TestBoundedJobs:
    @pytest.fixture(autouse=False)
    def _restore_jobs(self):
        snapshot = dict(retrieval_service._JOBS)
        yield
        retrieval_service._JOBS.clear()
        retrieval_service._JOBS.update(snapshot)

    def test_active_job_cap_rejects_extra_work(self, monkeypatch, _restore_jobs):
        release = threading.Event()

        def blocking_run(*, kepid, quarters=None, stage_callback=None):
            release.wait(timeout=10)
            return {"status": "completed", "retrieval": {"coverage_status": "complete"}}

        monkeypatch.setattr(retrieval_service, "run_target_analysis", blocking_run)
        monkeypatch.setattr(settings, "max_active_target_jobs", 1)
        monkeypatch.setattr(settings, "mast_public_retrieval_enabled", True)
        first = retrieval_service.start_target_analysis_job(kepid=10748393)
        try:
            with pytest.raises(retrieval_service.TargetLimitError):
                retrieval_service.start_target_analysis_job(kepid=11074178)
        finally:
            release.set()
        deadline = time.time() + 10
        while time.time() < deadline:
            job = retrieval_service.get_target_analysis_job(first["job_id"])
            if job and job["status"] == "completed":
                break
            time.sleep(0.05)
        assert job["status"] == "completed"

    def test_job_route_returns_429_when_saturated(self, monkeypatch, _restore_jobs):
        monkeypatch.setattr(settings, "mast_public_retrieval_enabled", True)
        monkeypatch.setattr(settings, "max_active_target_jobs", 1)
        retrieval_service._JOBS["seeded"] = {
            "job_id": "seeded",
            "kepid": 10748393,
            "status": "running",
            "stage": "running",
            "detail": {},
            "error": None,
            "result": None,
        }
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/v1/analysis/targets/10748393/jobs")
        assert response.status_code == 429
        assert response.json()["error_type"] == "job_capacity_exceeded"

    def test_stored_jobs_bounded_by_eviction(self, monkeypatch, _restore_jobs):
        def instant_run(*, kepid, quarters=None, stage_callback=None):
            return {"status": "completed", "retrieval": {"coverage_status": "complete"}}

        monkeypatch.setattr(retrieval_service, "run_target_analysis", instant_run)
        monkeypatch.setattr(settings, "mast_public_retrieval_enabled", True)
        monkeypatch.setattr(settings, "max_active_target_jobs", 5)
        monkeypatch.setattr(settings, "max_stored_target_jobs", 2)
        for kepid in (10748393, 11074178, 12058931):
            job = retrieval_service.start_target_analysis_job(kepid=kepid)
            deadline = time.time() + 10
            while time.time() < deadline:
                current = retrieval_service.get_target_analysis_job(job["job_id"])
                if current and current["status"] == "completed":
                    break
                time.sleep(0.02)
        assert len(retrieval_service._JOBS) <= 2


class TestProductionPackaging:
    def test_compose_wiring(self):
        compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        services = compose["services"]
        backend = services["backend"]
        frontend = services["frontend"]

        # Backend reachable on host only via localhost; single worker design.
        assert backend["ports"][0].startswith("127.0.0.1:")
        env = backend["environment"]
        assert env["ASTROTRANSIT_SERVING_CHECKPOINT"] == "/models/phase5/best_model.keras"
        assert "/models/phase5:ro" in backend["volumes"][0]
        assert frontend["build"]["args"]["VITE_API_BASE_URL"] == "/api/v1"
        assert frontend["depends_on"]["backend"]["condition"] == "service_healthy"

    def test_dockerfiles_and_nginx(self):
        backend_docker = (ROOT / "docker" / "Dockerfile.backend").read_text(encoding="utf-8")
        assert backend_docker.count("FROM ") == 2  # multi-stage
        assert "requirements.txt" in backend_docker
        assert '"--workers", "1"' in backend_docker
        assert "COPY data/manifests" in backend_docker
        copy_lines = [
            line.strip()
            for line in backend_docker.splitlines()
            if line.strip().upper().startswith("COPY ")
        ]
        assert not any("external" in line for line in copy_lines)

        frontend_docker = (ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
        assert frontend_docker.count("FROM ") == 2
        assert "npm ci" in frontend_docker
        assert "VITE_API_BASE_URL=/api/v1" in frontend_docker
        directive_lines = "\n".join(
            line
            for line in frontend_docker.splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        assert "localhost" not in directive_lines

        nginx = (ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
        assert "proxy_pass http://backend:8000;" in nginx
        assert "try_files $uri $uri/ /index.html;" in nginx
        assert "client_max_body_size 51m;" in nginx
        assert "Content-Security-Policy" in nginx

    def test_no_localhost_in_production_client_and_env_example_complete(self):
        client_ts = (ROOT / "frontend" / "src" / "api" / "client.ts").read_text(encoding="utf-8")
        assert "localhost:8000" not in client_ts
        assert "import.meta.env.VITE_API_BASE_URL || '/api/v1'" in client_ts

        env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        for var in [
            "ASTROTRANSIT_HTTP_PORT",
            "ASTROTRANSIT_BACKEND_PORT",
            "ASTROTRANSIT_CHECKPOINT_HOST_DIR",
            "ASTROTRANSIT_CORS_ORIGINS",
            "ASTROTRANSIT_MAX_UPLOAD_BYTES",
            "ASTROTRANSIT_LOG_LEVEL",
            "ASTROTRANSIT_MAST_RETRIEVAL_ENABLED",
            "ASTROTRANSIT_SERVING_CHECKPOINT",
            "ASTROTRANSIT_SERVING_CHECKPOINT_SHA256",
            "VITE_API_BASE_URL=/api/v1",
        ]:
            assert var in env_example, var

    def test_dockerignore_excludes_heavy_local_state(self):
        lines = [
            line.strip()
            for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for entry in [".venv", "external", "model-artifacts", "*.keras", "data/processed"]:
            assert entry in lines, entry
        assert "data/manifests" not in lines
