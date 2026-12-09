from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests


@pytest.fixture(scope="module")
def live_server() -> str:
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app.main:app", "--port", "8011"],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = "http://127.0.0.1:8011"
    try:
        deadline = time.time() + 20
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=1)
                pytest.fail(f"uvicorn exited early\nstdout={out}\nstderr={err}")
            try:
                r = requests.get(f"{base}/api/v1/health", timeout=1)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            pytest.fail("uvicorn did not become ready")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def test_http_health(live_server: str) -> None:
    r = requests.get(f"{live_server}/api/v1/health", timeout=15)
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is False
    assert body["pipeline_available"] is True
    # Phase 21 unified contract present on health.
    assert body["model_status"]["serving_model"]["artifact_role"] == "serving"
    assert body["model_status"]["serving_model"]["checkpoint_verified"] is True
    assert body["model_status"]["training_experiment"]["training_completed"] is True
    assert body["model_status"]["training_experiment"]["n_samples"] == 35
    assert body["model_status"]["training_experiment"]["served"] is False


def test_http_ready_consistent_with_health(live_server: str) -> None:
    health = requests.get(f"{live_server}/api/v1/health", timeout=15).json()
    r = requests.get(f"{live_server}/api/v1/ready", timeout=15)
    assert r.status_code == 200
    body = r.json()
    assert body["model_status"] == health["model_status"]
    assert body["status"] == "ok"


def test_http_metrics(live_server: str) -> None:
    r = requests.get(f"{live_server}/api/v1/metrics", timeout=15)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "experimental_not_domain_validated"
    assert body["model_version"] == "phase5_kepid_grouped_v1"
    assert body["threshold"] is None
    assert body["accuracy"] is None
    assert body["roc_auc"] is None
    assert body["model_status"]["training_experiment"]["n_kepids"] == 31


def test_http_datasets_info(live_server: str) -> None:
    r = requests.get(f"{live_server}/api/v1/datasets/info", timeout=10)
    assert r.status_code == 200
    body = r.json()
    assert body["manifest_id"] == "pilot_download_manifest_20261129T012221Z.json"
    assert body["is_live"] is False


def test_http_candidates_empty_verified_state(live_server: str) -> None:
    r = requests.get(f"{live_server}/api/v1/candidates", timeout=5)
    assert r.status_code == 200
    body = r.json()
    assert body == []


def test_http_predict_unavailable(live_server: str) -> None:
    r = requests.post(f"{live_server}/api/v1/predict", timeout=5)
    assert r.status_code == 503
    body = r.json()
    assert body["error_type"] == "model_unavailable"
