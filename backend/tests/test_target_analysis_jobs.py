"""Phase 16 tests: async target-analysis jobs, provenance schema (D15-2), CORS (D15-4).

Mocked MAST network and synthetic FITS only; no real downloads and no
official AstroNet test data are used.
"""

from __future__ import annotations

import hashlib
import time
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


def _fake_bls(kepid: int, n: int, *, truncate: bool = False) -> BLSSearchResult:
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
        warnings=["period_grid_truncated: 10 > 3"] if truncate else [],
        limitations=[],
    )


def _avail_info(kepid: int, quarters: list[int]) -> dict:
    return {
        "kepid": kepid,
        "query_status": "ok",
        "products_found": len(quarters),
        "products": [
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
            for q in quarters
        ],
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


def _manifest_for(path: Path) -> dict:
    content = path.read_bytes()
    return {
        "file": {
            "path": str(path),
            "filename": path.name,
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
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


def _patch_pipeline(monkeypatch, kepid: int, *, n_candidates: int = 1, truncate: bool = False):
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    bls = _fake_bls(kepid, n=n_candidates, truncate=truncate)
    monkeypatch.setattr(svc, "search_bls_from_preprocessing", lambda *_a, **_k: bls)
    monkeypatch.setattr(svc, "build_astronet_views", _ok_adapter)
    monkeypatch.setattr(svc, "get_model_service", lambda: FakeModel())


def _patch_fetch(monkeypatch, tmp_path: Path, kepid: int, *, fail_quarters=()):
    fits_path = _make_fits(tmp_path / f"kplr{kepid:09d}-q1_llc.fits", kepid=kepid)

    def fetch(kepid_: int, quarter: int, **_k):
        if quarter in fail_quarters:
            raise RuntimeError(f"simulated download failure for Q{quarter}")
        return _manifest_for(fits_path)

    monkeypatch.setattr(mast_client, "fetch_kepler_lightcurve", fetch)


@pytest.fixture()
def client():
    from backend.app.main import app

    return TestClient(app)


def _poll_job(client: TestClient, job_id: str, *, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    stages: list[str] = []
    last: dict | None = None
    while time.time() < deadline:
        res = client.get(f"/api/v1/analysis/targets/jobs/{job_id}")
        assert res.status_code == 200, res.text
        last = res.json()
        if last["stage"] not in stages:
            stages.append(last["stage"])
        if last["status"] in ("completed", "partially_completed", "failed"):
            last["_stages_seen"] = stages
            return last
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not reach terminal state; last={last}")


# --------------------------------------------------------------------- jobs

def test_job_lifecycle_completed(client, tmp_path: Path, monkeypatch):
    kepid = 12058931
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    _patch_fetch(monkeypatch, tmp_path, kepid)
    _patch_pipeline(monkeypatch, kepid, n_candidates=2)

    res = client.post(f"/api/v1/analysis/targets/{kepid}/jobs?quarters=1")
    assert res.status_code == 202, res.text
    job = res.json()
    assert job["kepid"] == kepid
    assert job["status"] in ("queued", "running")
    # Worker may legitimately have started before this snapshot was taken.
    assert job["stage"] in ("queued", "retrieving")
    assert job["result"] is None

    final = _poll_job(client, job["job_id"])
    assert final["status"] == "completed"
    assert final["stage"] == "completed"
    assert final["error"] is None
    result = final["result"]
    assert result is not None
    assert result["status"] == "completed"
    assert result["retrieval"]["coverage_status"] == "complete"
    analysis = result["analysis"]
    assert analysis is not None
    assert analysis["candidate_count"] == 2
    # D15-2: unified provenance exposed through the job result payload.
    prov = analysis["provenance"]
    assert prov["discovery_mode"] == "unified_d008"
    assert prov["unified_coverage"]["n_combined_observations"] > 0
    assert isinstance(prov["unified_file_outcomes"], list)
    assert len(prov["unified_file_outcomes"]) == 1


def test_job_partially_completed_on_partial_failure(client, tmp_path: Path, monkeypatch):
    kepid = 12058931
    _patch_availability(monkeypatch, _avail_info(kepid, [1, 2]))
    _patch_fetch(monkeypatch, tmp_path, kepid, fail_quarters={2})
    _patch_pipeline(monkeypatch, kepid, n_candidates=1)

    res = client.post(f"/api/v1/analysis/targets/{kepid}/jobs?quarters=1,2")
    assert res.status_code == 202, res.text
    final = _poll_job(client, res.json()["job_id"])
    assert final["status"] == "partially_completed"
    assert final["result"]["retrieval"]["coverage_status"] == "partial"
    assert final["result"]["analysis"] is not None


def test_job_unknown_id_returns_404(client):
    res = client.get("/api/v1/analysis/targets/jobs/00000000-0000-0000-0000-000000000000")
    assert res.status_code == 404
    assert res.json()["error_type"] == "not_found"


def test_job_invalid_quarters_param(client):
    res = client.post("/api/v1/analysis/targets/12058931/jobs?quarters=abc")
    assert res.status_code == 400
    assert res.json()["error_type"] == "invalid_quarters"


# ------------------------------------------------ substantiated stage events

def test_stage_callback_sequence_is_substantiated(tmp_path: Path, monkeypatch):
    """Deterministic (no threading): stages fire only at real checkpoints."""
    from backend.app.services.target_retrieval import run_target_analysis

    kepid = 12058931
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    _patch_fetch(monkeypatch, tmp_path, kepid)
    _patch_pipeline(monkeypatch, kepid, n_candidates=2)

    events: list[tuple[str, dict]] = []
    result = run_target_analysis(
        kepid=kepid,
        quarters=[1],
        stage_callback=lambda stage, detail: events.append((stage, dict(detail))),
    )
    assert result["status"] == "completed"
    stages = [s for s, _ in events]
    assert stages[0] == "retrieving"
    assert "preprocessing" in stages
    assert "searching" in stages
    assert stages.count("extracting") == 2
    assert stages.count("inferring") == 2
    retrieving = [d for s, d in events if s == "retrieving"][0]
    assert retrieving["quarter"] == 1
    searching = [d for s, d in events if s == "searching"][0]
    assert searching["n_combined_observations"] > 0
    assert searching["quarters_represented"] == [1]


def test_stage_callback_failure_does_not_break_pipeline(tmp_path: Path, monkeypatch):
    from backend.app.services.target_retrieval import run_target_analysis

    kepid = 12058931
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    _patch_fetch(monkeypatch, tmp_path, kepid)
    _patch_pipeline(monkeypatch, kepid, n_candidates=1)

    def boom(stage, detail):
        raise RuntimeError("observer failure")

    result = run_target_analysis(kepid=kepid, quarters=[1], stage_callback=boom)
    assert result["status"] == "completed"
    assert result["analysis"] is not None
    assert result["analysis"]["candidate_count"] == 1


# ------------------------------------------- D15-2 provenance over HTTP (sync)

def test_provenance_unified_fields_over_http(client, tmp_path: Path, monkeypatch):
    kepid = 12058931
    _patch_availability(monkeypatch, _avail_info(kepid, [1]))
    _patch_fetch(monkeypatch, tmp_path, kepid)
    _patch_pipeline(monkeypatch, kepid, n_candidates=1, truncate=True)

    res = client.post(f"/api/v1/analysis/targets/{kepid}?quarters=1")
    assert res.status_code == 200, res.text
    body = res.json()
    analysis = body["analysis"]
    prov = analysis["provenance"]
    assert prov["discovery_mode"] == "unified_d008"
    assert prov["unified_coverage"]["quarters_represented"] == [1]
    assert prov["unified_coverage"]["n_combined_observations"] > 0
    outcomes = prov["unified_file_outcomes"]
    assert len(outcomes) == 1
    assert outcomes[0]["status"] == "processed"
    # D15-3: truncation warning is present in the API result (and hence UI).
    assert analysis["discovery_warning_count"] >= 1
    assert any("period_grid_truncated" in w for w in analysis["discovery_warnings"])

    # Same fields via GET /analysis/{id}.
    got = client.get(f"/api/v1/analysis/{analysis['analysis_id']}")
    assert got.status_code == 200, got.text
    gprov = got.json()["provenance"]
    assert gprov["discovery_mode"] == "unified_d008"
    assert gprov["unified_file_outcomes"] == outcomes


# ------------------------------------------------------------------ D15-4 CORS

def test_cors_allows_frontend_dev_port_3000(client):
    res = client.options(
        "/api/v1/targets/search",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_rejects_unknown_origin(client):
    res = client.options(
        "/api/v1/targets/search",
        headers={
            "Origin": "http://untrusted.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.headers.get("access-control-allow-origin") != "http://untrusted.example.com"
    assert "access-control-allow-origin" not in res.headers
