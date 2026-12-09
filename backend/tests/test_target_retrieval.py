"""Phase 13 tests: automatic MAST target retrieval (mocked network, synthetic FITS).

No real MAST network access and no official AstroNet test data are used.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import astrotransit.data.mast_client as mast_client
from astrotransit.adapter.models import AdapterResult, ViewDiagnostics
from astrotransit.models.astronet_inference import InferenceResult
from astrotransit.search.models import BLSCandidate, BLSSearchConfig, BLSSearchResult


def _make_fits(path: Path, *, kepid: int, n: int = 400, period_days: float = 10.0) -> Path:
    from astropy.io import fits

    time = np.linspace(0.0, 100.0, n, dtype=np.float64)
    flux = np.ones(n, dtype=np.float64)
    phase = ((time - 5.0 + 0.5 * period_days) % period_days) - 0.5 * period_days
    flux[np.abs(phase) < 0.05] -= 0.01
    flux_err = np.full(n, 0.0001, dtype=np.float64)
    cols = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=flux_err),
        fits.Column(name="SAP_FLUX", format="D", array=flux.copy()),
        fits.Column(name="SAP_FLUX_ERR", format="D", array=flux_err.copy()),
        fits.Column(name="SAP_QUALITY", format="J", array=np.zeros(n, dtype=np.int32)),
        fits.Column(name="CADENCENO", format="J", array=np.arange(n, dtype=np.int32)),
    ]
    hdu = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    hdu.header["KEPLERID"] = kepid
    hdu.header["QUARTER"] = 1
    primary = fits.PrimaryHDU()
    primary.header["KEPLERID"] = kepid
    primary.header["OBJECT"] = f"KIC {kepid}"
    fits.HDUList([primary, hdu]).writeto(path, overwrite=True)
    return path


def _small_search_config() -> BLSSearchConfig:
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


def _fake_bls(kepid: int, n: int = 1) -> BLSSearchResult:
    cands = [
        BLSCandidate(
            candidate_id=f"kep{kepid:09d}-bls-{i:04d}-deadbeef{i:04d}",
            target_id=kepid,
            period_days=10.0 + i,
            epoch_bkjd=5.0,
            duration_hours=2.4,
            power=0.01 * i,
            depth=0.001 * i,
            snr=5.0 * i,
            n_transits_observed=3,
            n_points_in_transit=20,
            v_shape_metric=None,
            provenance={"method": "test", "source_sha256": "sha"},
        )
        for i in range(1, n + 1)
    ]
    return BLSSearchResult(
        source_path=None,
        source_sha256="sha",
        target_id=kepid,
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


def _avail_info(kepid: int, quarters: list[int], *, mismatch: bool = False) -> dict:
    products = []
    for q in quarters:
        products.append(
            {
                "obs_id": f"obs-{q}",
                "productFilename": f"kplr{kepid:09d}-q{q}_llc.fits",
                "dataURI": f"mast:KIC{kepid}/q{q}.fits",
                "description": f"Kepler LLC Q{q}",
                "size": 1000,
                "quarter": q,
                "identity_status": "match",
                "product_kepid": kepid,
            }
        )
    if mismatch:
        products.append(
            {
                "obs_id": "obs-bad",
                "productFilename": "kplr999999999-q9_llc.fits",
                "dataURI": "mast:KIC999999999/q9.fits",
                "description": "Kepler LLC Q9",
                "size": 1000,
                "quarter": 9,
                "identity_status": "mismatch",
                "product_kepid": 999999999,
            }
        )
    return {
        "kepid": kepid,
        "query_status": "ok",
        "products_found": len(products),
        "products": products,
        "quarters_available": sorted(set(quarters)),
        "identity_issues": [],
        "n_identity_matching_products": len(quarters),
    }


def _patch_availability(monkeypatch, info: dict) -> None:
    monkeypatch.setattr(
        mast_client,
        "inspect_kepler_long_cadence_availability_with_retry",
        lambda kepid, **_k: dict(info),
    )


def _manifest_for(path: Path, *, sha: str | None = None) -> dict:
    content = path.read_bytes()
    return {
        "file": {
            "path": str(path),
            "filename": path.name,
            "size_bytes": len(content),
            "sha256": sha or hashlib.sha256(content).hexdigest(),
        },
        "source": {"obs_id": "obs-1"},
    }


class FakeModel:
    def predict_adapter_result(self, adapter_result):
        return InferenceResult(
            status="ok",
            candidate_id=adapter_result.candidate_id,
            kepid=adapter_result.kepid,
            score=0.42,
            score_name="raw_sigmoid_output",
            model_name="experimental_fake",
            checkpoint_path="x",
            checkpoint_sha256="h",
            adapter_config_hash="cfg",
            provenance={
                "experimental": True,
                "scientifically_validated": False,
                "adapter_provenance": adapter_result.provenance,
            },
        )


def _ok_adapter(**kwargs):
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


def _patch_pipeline(monkeypatch, kepid: int, *, n_candidates: int = 1) -> None:
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls(kepid, n=n_candidates)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)
    monkeypatch.setattr(svc, "build_astronet_views", _ok_adapter)
    monkeypatch.setattr(svc, "get_model_service", lambda: FakeModel())


@pytest.fixture()
def client():
    from backend.app.main import app

    return TestClient(app)


# ---------------------------------------------------------------- search

def test_search_by_kepid_verified(client, monkeypatch):
    kepid = 10748393
    _patch_availability(monkeypatch, _avail_info(kepid, [1, 2, 3]))
    resp = client.get("/api/v1/targets/search", params={"query": str(kepid)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"][0]["kepid"] == kepid
    assert body["results"][0]["verified_target"] is True
    assert len(body["curated_examples"]) >= 1


def test_search_by_kic_format(client, monkeypatch):
    kepid = 11074178
    _patch_availability(monkeypatch, _avail_info(kepid, [4]))
    resp = client.get("/api/v1/targets/search", params={"query": f"KIC {kepid}"})
    assert resp.status_code == 200
    assert resp.json()["results"][0]["verified_target"] is True


def test_search_text_query_returns_no_results_but_curated(client, monkeypatch):
    _patch_availability(monkeypatch, _avail_info(1, [1]))
    resp = client.get("/api/v1/targets/search", params={"query": "some star name"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"] == []
    assert len(body["curated_examples"]) >= 1


def test_search_no_observations(client, monkeypatch):
    kepid = 4242424
    _patch_availability(monkeypatch, _avail_info(kepid, []))
    resp = client.get("/api/v1/targets/search", params={"query": str(kepid)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"][0]["verified_target"] is False
    assert "No Kepler" in body["results"][0]["notes"][0]


# ---------------------------------------------------------------- availability

def test_availability_ok_with_identity_issue(client, monkeypatch):
    kepid = 12058931
    _patch_availability(monkeypatch, _avail_info(kepid, [2, 1], mismatch=True))
    resp = client.get(f"/api/v1/targets/{kepid}/availability")
    assert resp.status_code == 200
    body = resp.json()
    assert body["query_status"] == "ok"
    assert body["quarters_available"] == [1, 2]
    assert body["identity_matching_products"] == 2
    assert body["products_found"] == 3


def test_availability_empty(client, monkeypatch):
    kepid = 5555555
    _patch_availability(monkeypatch, _avail_info(kepid, []))
    resp = client.get(f"/api/v1/targets/{kepid}/availability")
    assert resp.status_code == 200
    body = resp.json()
    assert body["quarters_available"] == []
    assert body["products_found"] == 0


def test_availability_mast_error_returns_404(client, monkeypatch):
    kepid = 6666666
    _patch_availability(
        monkeypatch,
        {"kepid": kepid, "query_status": "error", "error": "boom", "products": []},
    )
    resp = client.get(f"/api/v1/targets/{kepid}/availability")
    assert resp.status_code == 404
    assert resp.json()["error_type"] == "target_unavailable"


def test_availability_disabled_returns_403(client, monkeypatch):
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "mast_public_retrieval_enabled", False)
    resp = client.get("/api/v1/targets/10748393/availability")
    assert resp.status_code == 403
    assert resp.json()["error_type"] == "target_retrieval_disabled"


# ---------------------------------------------------------------- automatic analysis

def test_target_analysis_integration_single_quarter(client, tmp_path: Path, monkeypatch):
    kepid = 7070707
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q1_llc.fits", kepid=kepid)
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    monkeypatch.setattr(
        mast_client, "fetch_kepler_lightcurve", lambda *a, **_k: _manifest_for(fits_path)
    )
    _patch_pipeline(monkeypatch, kepid, n_candidates=1)

    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["kepid"] == kepid
    assert body["retrieval"]["status"] == "ok"
    assert body["retrieval"]["selected_quarters"] == [1]
    assert body["files"][0]["status"] == "downloaded"
    assert len(body["analyses"]) == 1
    assert body["analyses"][0]["candidate_count"] == 1
    assert body["analyses"][0]["candidates"][0]["inference"]["score"] == pytest.approx(0.42)
    assert body["analyses"][0]["candidates"][0]["inference"]["experimental"] is True
    # no local filesystem paths leaked to the frontend
    assert str(tmp_path) not in resp.text


def test_target_analysis_partial_download_failure(client, tmp_path: Path, monkeypatch):
    kepid = 7070708
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q1_llc.fits", kepid=kepid)
    _patch_availability(monkeypatch, _avail_info(kepid, [1, 2]))

    def flaky(k, quarter, **_kw):
        if int(quarter) == 2:
            raise RuntimeError(f"download failed for {tmp_path}/q2.fits")
        return _manifest_for(fits_path)

    monkeypatch.setattr(mast_client, "fetch_kepler_lightcurve", flaky)
    _patch_pipeline(monkeypatch, kepid, n_candidates=1)

    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval"]["status"] == "partial"
    assert len(body["retrieval"]["failures"]) == 1
    assert body["retrieval"]["failures"][0]["quarter"] == 2
    assert len(body["analyses"]) == 1
    assert str(tmp_path) not in resp.text


def test_target_analysis_duplicate_sha_skipped(client, tmp_path: Path, monkeypatch):
    kepid = 7070709
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q1_llc.fits", kepid=kepid)
    _patch_availability(monkeypatch, _avail_info(kepid, [1, 2]))
    monkeypatch.setattr(
        mast_client, "fetch_kepler_lightcurve", lambda *a, **_k: _manifest_for(fits_path)
    )
    _patch_pipeline(monkeypatch, kepid, n_candidates=1)

    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    statuses = [f["status"] for f in body["files"]]
    assert statuses.count("skipped_duplicate") == 1
    assert len(body["analyses"]) == 1


def test_target_analysis_checksum_mismatch_fails_closed(client, tmp_path: Path, monkeypatch):
    kepid = 7070710
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q1_llc.fits", kepid=kepid)
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    monkeypatch.setattr(
        mast_client,
        "fetch_kepler_lightcurve",
        lambda *a, **_k: _manifest_for(fits_path, sha="0" * 64),
    )
    _patch_pipeline(monkeypatch, kepid)

    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "failed"
    assert body["analyses"] == []
    assert body["retrieval"]["failures"][0]["quarter"] == 1


def test_target_analysis_no_observations(client, monkeypatch):
    kepid = 7070711
    _patch_availability(monkeypatch, _avail_info(kepid, []))
    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "failed"
    assert body["retrieval"]["status"] == "unavailable"
    assert body["analyses"] == []


def test_target_analysis_invalid_quarter(client, monkeypatch):
    kepid = 7070712
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    resp = client.post(f"/api/v1/analysis/targets/{kepid}", params={"quarters": "7"})
    assert resp.status_code == 400
    assert resp.json()["error_type"] == "invalid_quarter"


def test_target_analysis_product_limit(client, monkeypatch):
    kepid = 7070713
    _patch_availability(monkeypatch, _avail_info(kepid, list(range(0, 25))))
    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 422
    assert resp.json()["error_type"] == "product_limit_exceeded"


def test_target_analysis_zero_candidates(client, tmp_path: Path, monkeypatch):
    kepid = 7070714
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q1_llc.fits", kepid=kepid)
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    monkeypatch.setattr(
        mast_client, "fetch_kepler_lightcurve", lambda *a, **_k: _manifest_for(fits_path)
    )
    _patch_pipeline(monkeypatch, kepid, n_candidates=0)

    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["analyses"][0]["discovery_status"] == "no_candidates"
    assert body["analyses"][0]["candidates"] == []


def test_target_analysis_quarters_subset(client, tmp_path: Path, monkeypatch):
    kepid = 7070715
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q2_llc.fits", kepid=kepid)
    _patch_availability(monkeypatch, _avail_info(kepid, [1, 2, 3]))
    seen: list[int] = []

    def fetch(k, quarter, **_kw):
        seen.append(int(quarter))
        return _manifest_for(fits_path)

    monkeypatch.setattr(mast_client, "fetch_kepler_lightcurve", fetch)
    _patch_pipeline(monkeypatch, kepid, n_candidates=1)

    resp = client.post(f"/api/v1/analysis/targets/{kepid}", params={"quarters": "2"})
    assert resp.status_code == 200
    assert seen == [2]
    assert resp.json()["retrieval"]["selected_quarters"] == [2]
