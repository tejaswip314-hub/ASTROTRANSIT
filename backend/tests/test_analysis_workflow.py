from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from astrotransit.adapter.models import AdapterFailure, AdapterResult, ViewDiagnostics
from astrotransit.models.astronet_inference import InferenceFailure, InferenceResult
from astrotransit.search.models import BLSCandidate, BLSSearchConfig, BLSSearchResult


def _make_fits(
    path: Path, *, kepid: int = 1234567, n: int = 400, period_days: float = 10.0
) -> Path:
    """Create a minimal synthetic Kepler-like light-curve FITS for tests."""
    from astropy.io import fits

    time = np.linspace(0.0, 100.0, n, dtype=np.float64)  # BKJD-like
    flux = np.ones(n, dtype=np.float64)
    # inject a simple repeating dip
    phase = ((time - 5.0 + 0.5 * period_days) % period_days) - 0.5 * period_days
    in_transit = np.abs(phase) < (0.1 / 2.0)  # ~2.4h
    flux[in_transit] -= 0.01
    flux_err = np.full(n, 0.0001, dtype=np.float64)
    sap_flux = flux.copy()
    sap_flux_err = flux_err.copy()
    quality = np.zeros(n, dtype=np.int32)
    cadenceno = np.arange(n, dtype=np.int32)

    cols = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=flux_err),
        fits.Column(name="SAP_FLUX", format="D", array=sap_flux),
        fits.Column(name="SAP_FLUX_ERR", format="D", array=sap_flux_err),
        fits.Column(name="SAP_QUALITY", format="J", array=quality),
        fits.Column(name="CADENCENO", format="J", array=cadenceno),
    ]
    hdu = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    hdu.header["KEPLERID"] = kepid
    hdu.header["QUARTER"] = 1
    primary = fits.PrimaryHDU()
    primary.header["KEPLERID"] = kepid
    primary.header["OBJECT"] = f"KIC {kepid}"
    hdul = fits.HDUList([primary, hdu])
    hdul.writeto(path, overwrite=True)
    return path


def _make_fits_bytes(tmp_path: Path, **kwargs) -> tuple[bytes, int, Path]:
    kepid = int(kwargs.get("kepid", 1234567))
    path = _make_fits(tmp_path / f"kplr{kepid:09d}-test_llc.fits", **kwargs)
    return path.read_bytes(), kepid, path


def _small_search_config() -> BLSSearchConfig:
    # Controlled grid for tests; not a scientific optimum.
    return BLSSearchConfig(
        period_min_days=5.0,
        period_max_days=20.0,
        duration_min_hours=1.0,
        duration_max_hours=6.0,
        n_durations=3,
        min_n_transits=2,
        frequency_factor=1.0,
        max_periods=500,
        top_n_peaks=2,
        min_observations=50,
        min_baseline_fraction=1.0,
    )


def _fake_bls_result(target_id: int, source_sha256: str, n: int = 2) -> BLSSearchResult:
    cands = []
    for i in range(1, n + 1):
        cands.append(
            BLSCandidate(
                candidate_id=f"kep{target_id:09d}-bls-{i:04d}-deadbeef{i:04d}",
                target_id=target_id,
                period_days=10.0 + i,
                epoch_bkjd=5.0,
                duration_hours=2.4,
                power=0.01 * i,
                depth=0.001 * i,
                snr=5.0 * i,
                n_transits_observed=3,
                n_points_in_transit=20,
                v_shape_metric=None,
                provenance={
                    "method": "astropy.timeseries.BoxLeastSquares",
                    "source_sha256": source_sha256,
                },
            )
        )
    return BLSSearchResult(
        source_path=None,
        source_sha256=source_sha256,
        target_id=target_id,
        config=_small_search_config(),
        preprocessing_provenance={},
        usable_baseline_days=100.0,
        n_observations=400,
        periods_evaluated=100,
        durations_evaluated=3,
        period_grid_min_days=5.0,
        period_grid_max_days=20.0,
        candidates=cands,
        periodogram=None,
        warnings=[],
        limitations=[],
    )


@pytest.fixture()
def client():
    from backend.app.main import app

    return TestClient(app)


def test_ready_endpoint(client):
    resp = client.get("/api/v1/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert "pipeline_available" in body
    assert "model_loadable" in body
    assert "notes" in body


def test_analyze_rejects_non_fits_extension(client):
    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("bad.txt", b"notfits", "text/plain")},
        data={"kepid": "123"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error_type"] == "invalid_file_type"


def test_analyze_rejects_empty_upload(client):
    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("a.fits", b"", "application/octet-stream")},
        data={"kepid": "1234567"},
    )
    assert resp.status_code == 400
    assert resp.json()["error_type"] == "invalid_upload"


def test_analyze_rejects_kepid_mismatch(client, tmp_path: Path):
    content, _, _ = _make_fits_bytes(tmp_path, kepid=1234567)
    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": "9999999"},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["error_type"] == "fits_identity_invalid"
    assert body["context"]["status"] in {
        "mismatch",
        "missing_kepid_header",
        "conflicting_kepid_header",
        "malformed_kepid_header",
    }


def test_analysis_not_found(client):
    resp = client.get("/api/v1/analysis/does-not-exist")
    assert resp.status_code == 404
    assert resp.json()["error_type"] == "not_found"


def test_workflow_zero_candidates_preserves_discovery_status(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=1111111)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    empty = _fake_bls_result(kepid, "sha", n=0)
    empty.candidates = []
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: empty)

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["discovery_status"] == "no_candidates"
    assert body["candidate_count"] == 0
    assert body["candidates"] == []
    assert body["scientific_validation_status"] == "not_scientifically_validated"


def test_workflow_adapter_failure_preserves_other_candidates(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=2222222)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls_result(kepid, "sha", n=2)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)

    real_build = svc.build_astronet_views

    def flaky_adapter(**kwargs):
        if kwargs["candidate_id"].endswith("0001-deadbeef0001"):
            return AdapterFailure(
                status="failed",
                candidate_id=kwargs["candidate_id"],
                kepid=kwargs["kepid"],
                reason="boom",
                error_code="test_failure",
                diagnostics={},
                provenance={},
            )
        return real_build(**kwargs)

    monkeypatch.setattr(svc, "build_astronet_views", flaky_adapter)

    class FakeModel:
        def predict_adapter_result(self, adapter_result):
            return InferenceResult(
                status="ok",
                candidate_id=adapter_result.candidate_id,
                kepid=adapter_result.kepid,
                score=0.42,
                score_name="raw_sigmoid_output",
                model_name="experimental_astronet_tf2_phase5_external_checkpoint",
                checkpoint_path="x",
                checkpoint_sha256="h",
                adapter_config_hash="cfg",
                provenance={
                    "experimental": True,
                    "scientifically_validated": False,
                    "adapter_provenance": adapter_result.provenance,
                },
            )

    monkeypatch.setattr(svc, "get_model_service", lambda: FakeModel())

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["candidate_count"] == 2
    c1, c2 = body["candidates"]
    assert c1["adapter"]["status"] == "failed"
    assert c1["inference"]["status"] == "not_run"
    assert c2["adapter"]["status"] == "ok"
    assert c2["inference"]["status"] == "ok"
    assert c2["inference"]["score"] == pytest.approx(0.42)
    assert c2["inference"]["experimental"] is True
    assert c2["inference"]["scientifically_validated"] is False
    # discovery preserved
    assert c1["discovery"]["candidate_id"].endswith("0001-deadbeef0001")


def test_workflow_inference_failure_preserves_discovery(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=3333333)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls_result(kepid, "sha", n=1)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)

    def ok_adapter(**kwargs):
        return AdapterResult(
            status="ok",
            candidate_id=kwargs["candidate_id"],
            kepid=kwargs["kepid"],
            global_view=np.zeros((2001, 1), dtype=np.float32),
            local_view=np.zeros((201, 1), dtype=np.float32),
            global_diagnostics=ViewDiagnostics(
                "global_view", 2001, 1, -1, 1, 10, 0, 2001, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            local_diagnostics=ViewDiagnostics(
                "local_view", 201, 1, -1, 1, 10, 0, 201, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            provenance={"config_hash": "cfg", "adapter_spec_version": "v"},
        )

    monkeypatch.setattr(svc, "build_astronet_views", ok_adapter)

    class BadModel:
        def predict_adapter_result(self, adapter_result):
            return InferenceFailure(
                status="failed",
                candidate_id=adapter_result.candidate_id,
                kepid=adapter_result.kepid,
                error_code="boom",
                reason="bad",
                diagnostics={},
                provenance={"expected_sha256": "h"},
            )

    monkeypatch.setattr(svc, "get_model_service", lambda: BadModel())

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200
    body = resp.json()
    cand = body["candidates"][0]
    assert cand["discovery"]["candidate_id"]
    assert cand["adapter"]["status"] == "ok"
    assert cand["inference"]["status"] == "failed"
    assert cand["inference"]["experimental"] is True
    assert cand["inference"]["scientifically_validated"] is False
    assert body["status"] == "completed"  # BLS discovery completed; failures recorded per candidate


def test_workflow_model_unavailable_preserves_discovery(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=4444444)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls_result(kepid, "sha", n=1)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)

    def ok_adapter(**kwargs):
        return AdapterResult(
            status="ok",
            candidate_id=kwargs["candidate_id"],
            kepid=kwargs["kepid"],
            global_view=np.zeros((2001, 1), dtype=np.float32),
            local_view=np.zeros((201, 1), dtype=np.float32),
            global_diagnostics=ViewDiagnostics(
                "global_view", 2001, 1, -1, 1, 10, 0, 2001, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            local_diagnostics=ViewDiagnostics(
                "local_view", 201, 1, -1, 1, 10, 0, 201, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            provenance={"config_hash": "cfg"},
        )

    monkeypatch.setattr(svc, "build_astronet_views", ok_adapter)
    monkeypatch.setattr(
        svc, "get_model_service", lambda: (_ for _ in ()).throw(RuntimeError("no model"))
    )

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200
    body = resp.json()
    cand = body["candidates"][0]
    assert cand["discovery"]["candidate_id"]
    assert cand["inference"]["status"] == "unavailable"
    assert cand["inference"]["score"] is None
    assert cand["inference"]["experimental"] is True


def test_no_koi_d011_d014_fields_enter_model_tensors(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=5555555)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls_result(kepid, "sha", n=1)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)

    captured: dict = {}

    def spy_adapter(**kwargs):
        captured["adapter_kwargs"] = kwargs
        return AdapterResult(
            status="ok",
            candidate_id=kwargs["candidate_id"],
            kepid=kwargs["kepid"],
            global_view=np.zeros((2001, 1), dtype=np.float32),
            local_view=np.zeros((201, 1), dtype=np.float32),
            global_diagnostics=ViewDiagnostics(
                "global_view", 2001, 1, -1, 1, 10, 0, 2001, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            local_diagnostics=ViewDiagnostics(
                "local_view", 201, 1, -1, 1, 10, 0, 201, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            provenance={"config_hash": "cfg"},
        )

    class SpyModel:
        def predict_adapter_result(self, adapter_result):
            captured["adapter_result"] = adapter_result
            return InferenceResult(
                status="ok",
                candidate_id=adapter_result.candidate_id,
                kepid=adapter_result.kepid,
                score=0.1,
                score_name="raw_sigmoid_output",
                model_name="m",
                checkpoint_path="x",
                checkpoint_sha256="h",
                adapter_config_hash="cfg",
                provenance={
                    "experimental": True,
                    "scientifically_validated": False,
                    "adapter_provenance": {},
                },
            )

    monkeypatch.setattr(svc, "build_astronet_views", spy_adapter)
    monkeypatch.setattr(svc, "get_model_service", lambda: SpyModel())

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200

    # adapter inputs only time/flux/ephemeris/ids/provenance
    forbidden = {"koi", "disposition", "d011", "d014", "label", "kepoi_name"}
    adapter_keys = {k.lower() for k in captured["adapter_kwargs"].keys()}
    assert not (adapter_keys & forbidden)
    # inspect serialized provenance passed to adapter
    prov_blob = str(captured["adapter_kwargs"].get("provenance", "")).lower()
    assert "koi_pdisposition" not in prov_blob
    assert "kepoi_name" not in prov_blob
    # model received only AdapterResult views
    ar = captured["adapter_result"]
    assert ar.global_view.shape == (2001, 1)
    assert ar.local_view.shape == (201, 1)


def test_candidate_result_retrieval_endpoint(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=6666666)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls_result(kepid, "sha", n=1)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)
    monkeypatch.setattr(
        svc,
        "build_astronet_views",
        lambda **kwargs: AdapterFailure(
            status="failed",
            candidate_id=kwargs["candidate_id"],
            kepid=kwargs["kepid"],
            reason="x",
            error_code="x",
            diagnostics={},
            provenance={},
        ),
    )
    monkeypatch.setattr(
        svc, "get_model_service", lambda: (_ for _ in ()).throw(RuntimeError("no model"))
    )

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200
    body = resp.json()
    analysis_id = body["analysis_id"]
    cand_id = body["candidates"][0]["candidate_id"]

    got = client.get(f"/api/v1/analysis/{analysis_id}")
    assert got.status_code == 200
    assert got.json()["analysis_id"] == analysis_id

    got_c = client.get(f"/api/v1/analysis/{analysis_id}/candidates/{cand_id}")
    assert got_c.status_code == 200
    assert got_c.json()["candidate_id"] == cand_id
    assert got_c.json()["discovery"]["candidate_id"] == cand_id


@pytest.mark.slow
def test_full_workflow_real_components_synthetic_input(client, tmp_path: Path, monkeypatch):
    """Integration smoke: real preprocessing/BLS/adapter/inference on synthetic FITS."""
    period_days = 10.0
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=7777777, n=800, period_days=period_days)
    from backend.app.services import analysis as svc

    # Real components, but constrained search grid (no uncontrolled full-scale search).
    targeted = BLSSearchConfig(
        period_min_days=8.0,
        period_max_days=12.0,
        duration_min_hours=1.0,
        duration_max_hours=4.0,
        n_durations=3,
        min_n_transits=2,
        frequency_factor=1.0,
        max_periods=300,
        top_n_peaks=2,
        min_observations=50,
        min_baseline_fraction=1.0,
    )
    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: targeted)

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("kplr0007777777-test_llc.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["scientific_validation_status"] == "not_scientifically_validated"
    assert body["provenance"]["kepid"] == kepid
    assert body["provenance"]["source_fits_sha256s"]
    assert body["discovery_status"] == "ok"
    assert body["candidate_count"] >= 1

    # Full per-stage structure exercised on real components.
    saw_inference = False
    for cand in body["candidates"]:
        assert cand["discovery"]["candidate_id"]
        assert cand["discovery"]["period_days"] > 0
        assert cand["extraction"]["status"] in {"ok", "excluded", "failed"}
        assert cand["adapter"]["status"] in {"ok", "failed"}
        assert cand["inference"]["status"] in {"ok", "failed", "not_run", "unavailable"}
        assert cand["inference"]["experimental"] is True
        assert cand["inference"]["scientifically_validated"] is False
        if cand["inference"]["status"] == "ok":
            saw_inference = True
            assert 0.0 <= cand["inference"]["score"] <= 1.0
            assert cand["inference"]["score_name"] == "raw_sigmoid_output"
            assert cand["inference"]["checkpoint_sha256"]
            assert cand["provenance"]["checkpoint_sha256"] == cand["inference"]["checkpoint_sha256"]
    # At least one candidate should pass adapter+inference on this clean synthetic signal.
    assert saw_inference, body["candidates"]


def test_preprocessing_failure_returns_structured_error(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=8888881)
    from backend.app.services import analysis as svc

    def boom(*_a, **_k):
        raise RuntimeError("preprocess boom")

    monkeypatch.setattr(svc, "preprocess_lightcurve_file", boom)
    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_type"] == "preprocessing_failed"
    assert "boom" in body["detail"]


def test_bls_failure_returns_structured_error(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=8888882)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    monkeypatch.setattr(
        svc,
        "search_bls_from_preprocessing",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("bls boom")),
    )
    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_type"] == "bls_failed"


def test_no_threshold_based_classification_in_response(client, tmp_path: Path, monkeypatch):
    content, kepid, _ = _make_fits_bytes(tmp_path, kepid=8888883)
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls_result(kepid, "sha", n=1)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)

    def ok_adapter(**kwargs):
        return AdapterResult(
            status="ok",
            candidate_id=kwargs["candidate_id"],
            kepid=kwargs["kepid"],
            global_view=np.zeros((2001, 1), dtype=np.float32),
            local_view=np.zeros((201, 1), dtype=np.float32),
            global_diagnostics=ViewDiagnostics(
                "global_view", 2001, 1, -1, 1, 10, 0, 2001, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            local_diagnostics=ViewDiagnostics(
                "local_view", 201, 1, -1, 1, 10, 0, 201, 0, 1, 1, 1, 0, 0, -1, 1
            ),
            provenance={"config_hash": "cfg"},
        )

    class FakeModel:
        def predict_adapter_result(self, adapter_result):
            return InferenceResult(
                status="ok",
                candidate_id=adapter_result.candidate_id,
                kepid=adapter_result.kepid,
                score=0.99,
                score_name="raw_sigmoid_output",
                model_name="experimental_astronet_tf2_phase5_external_checkpoint",
                checkpoint_path="x",
                checkpoint_sha256="h",
                adapter_config_hash="cfg",
                provenance={
                    "experimental": True,
                    "scientifically_validated": False,
                    "adapter_provenance": {},
                },
            )

    monkeypatch.setattr(svc, "build_astronet_views", ok_adapter)
    monkeypatch.setattr(svc, "get_model_service", lambda: FakeModel())

    resp = client.post(
        "/api/v1/analysis/fits",
        files={"file": ("k.fits", content, "application/octet-stream")},
        data={"kepid": str(kepid)},
    )
    body = resp.json()
    inf = body["candidates"][0]["inference"]
    assert inf["score"] == pytest.approx(0.99)
    assert "label" not in inf
    assert "is_planet" not in inf
    assert "classification" not in inf
    assert inf["scientifically_validated"] is False
