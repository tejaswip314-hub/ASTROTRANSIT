from __future__ import annotations

import asyncio

from backend.app.api.routes import candidates, datasets_info, health, metrics, predict
from backend.app.main import app


def test_health_endpoint_reports_unavailable_model() -> None:
    data = health()
    assert data.status in {"ok", "degraded"}
    assert data.pipeline_available is True
    assert data.app_version
    # Phase 21: process health is separate from model load state.
    # model_loaded mirrors the serving model's loaded fact (it may be True
    # if an earlier in-process analysis legitimately loaded the model);
    # health itself must never trigger loading.
    assert data.model_status is not None
    assert data.model_loaded is data.model_status.serving_model.loaded


def test_metrics_endpoint_reports_experimental_serving_model() -> None:
    data = metrics()
    # Phase 21: the Phase 5 checkpoint is the (experimental) serving model;
    # the old "untrained"/"no_verified_artefact_available" single-branch
    # convention no longer describes the system.
    assert data.status == "experimental_not_domain_validated"
    assert data.model_version == "phase5_kepid_grouped_v1"
    assert data.run_id == "phase5_kepid_grouped_v1"
    # No fabricated threshold or evaluation metrics.
    assert data.threshold is None
    assert data.accuracy is None
    assert data.precision is None
    assert data.recall is None
    assert data.f1_score is None
    assert data.roc_auc is None
    assert data.confusion_matrix is None
    assert data.model_status is not None
    if data.model_status.training_experiment.training_completed:
        assert data.model_status.training_experiment.n_samples == 35
        assert data.model_status.training_experiment.n_kepids == 31
        assert data.model_status.training_experiment.served is False


def test_datasets_info_uses_verified_offline_manifest() -> None:
    data = datasets_info()
    assert data.is_live is False
    assert data.is_stale is True
    assert data.is_demo is False
    assert data.manifest_id == "pilot_download_manifest_20261129T012221Z.json"
    assert data.manifest_sha256 == "423dc90ccbbd0859507799519fc903b9a4b0c82075f2cb02ea8df0e8a559dadf"  # noqa: E501
    assert data.verified_fits_count == 471
    assert data.target_kepids_count == 30
    assert data.total_koi_snapshot == 9564
    assert data.download_manifest is not None
    assert data.download_manifest.source_status in {
        "verified_offline_manifest",
        "manifest_present_unverified_hash",
    }
    assert any(a.manifest_type == "koi_catalogue_manifest" for a in data.artifacts)


def test_candidates_endpoint_returns_no_demo_discoveries() -> None:
    data = candidates()
    assert isinstance(data, list)
    # No verified discovery artifact exists; must not return demo catalogue rows.
    assert data == []


def test_predict_endpoint_is_unavailable_without_verified_model() -> None:
    response = asyncio.run(predict(file=None))
    assert response.status_code == 503
    body = response.body
    import json

    payload = json.loads(body.decode("utf-8"))
    assert payload["error_type"] == "model_unavailable"
    assert payload["context"]["status"] == "no_verified_artefact_available"
    assert "does not simulate predictions" in payload["detail"]


def test_health_ready_metrics_share_model_status() -> None:
    from backend.app.api.routes import ready

    health_data = health()
    ready_data = ready()
    metrics_data = metrics()
    assert health_data.model_status is not None
    assert ready_data.model_status == health_data.model_status
    assert metrics_data.model_status == health_data.model_status
    serving = health_data.model_status.serving_model
    training = health_data.model_status.training_experiment
    assert serving.artifact_role == "serving"
    assert training.artifact_role == "training_experiment"
    assert training.served is False
    assert training.loaded is False
    assert training.threshold is None
    assert serving.scientifically_validated is False
    assert training.scientifically_validated is False


def test_app_has_expected_routes() -> None:
    schema = app.openapi()
    paths = set((schema.get("paths") or {}).keys())
    assert "/api/v1/health" in paths
    assert "/api/v1/ready" in paths
    assert "/api/v1/metrics" in paths
    assert "/api/v1/datasets/info" in paths
    assert "/api/v1/candidates" in paths
    assert "/api/v1/predict" in paths
