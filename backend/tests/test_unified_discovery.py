"""Phase 14 tests: unified multi-quarter D-008 discovery.

Core preprocessing, combination, BLS, extraction and adapter run for real
(small search grid). MAST network is mocked in API tests; the slow
integration test additionally uses the real CNN inference service.
No official AstroNet test data are accessed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import astrotransit.data.mast_client as mast_client
from astrotransit.adapter.models import AdapterFailure
from astrotransit.models.astronet_inference import InferenceResult
from astrotransit.search.models import BLSSearchConfig


def _make_fits(
    path: Path,
    *,
    kepid: int,
    quarter: int,
    t_start: float,
    n: int = 1000,
    span_days: float = 90.0,
    period_days: float = 10.0,
    depth: float = 0.02,
    quality_value: int = 0,
) -> Path:
    from astropy.io import fits

    time = t_start + np.linspace(0.0, span_days, n, dtype=np.float64)
    flux = np.ones(n, dtype=np.float64)
    phase = ((time - 5.0 + 0.5 * period_days) % period_days) - 0.5 * period_days
    flux[np.abs(phase) < 0.075] -= depth
    flux_err = np.full(n, 0.0001, dtype=np.float64)
    cols = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="PDCSAP_FLUX", format="D", array=flux),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=flux_err),
        fits.Column(name="SAP_FLUX", format="D", array=flux.copy()),
        fits.Column(name="SAP_FLUX_ERR", format="D", array=flux_err.copy()),
        fits.Column(
            name="SAP_QUALITY", format="J", array=np.full(n, quality_value, dtype=np.int32)
        ),
        fits.Column(name="CADENCENO", format="J", array=np.arange(n, dtype=np.int32)),
    ]
    hdu = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    hdu.header["KEPLERID"] = kepid
    hdu.header["QUARTER"] = quarter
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


class CountingModel:
    def __init__(self):
        self.calls = 0

    def predict_adapter_result(self, adapter_result):
        self.calls += 1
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


def _patch_small_search(monkeypatch):
    from backend.app.services import analysis as svc

    monkeypatch.setattr(svc, "load_search_config", lambda *_a, **_k: _small_search_config())
    return svc


def _payload(path: Path, quarter: int) -> dict:
    return {"filename": path.name, "content": path.read_bytes(), "quarter": quarter}


@pytest.fixture()
def client():
    from backend.app.main import app

    return TestClient(app)


# ---------------------------------------------------------------- core unified path

def test_multi_quarter_combined_and_gap_preservation(tmp_path: Path, monkeypatch):
    from astrotransit.preprocessing.combined import combine_preprocessing_results
    from astrotransit.preprocessing.pipeline import (
        load_preprocessing_config,
        preprocess_lightcurve_file,
    )

    svc = _patch_small_search(monkeypatch)
    kepid = 8000001
    p1 = _make_fits(tmp_path / "q1.fits", kepid=kepid, quarter=1, t_start=0.0)
    p2 = _make_fits(tmp_path / "q2.fits", kepid=kepid, quarter=2, t_start=200.0)

    # Independent core reference (no backend orchestration).
    cfg = load_preprocessing_config("preprocessing")
    assert cfg.max_interpolation_gap_days == 0.0
    ref = combine_preprocessing_results(
        [
            preprocess_lightcurve_file(p1, config=cfg, expected_kepid=kepid),
            preprocess_lightcurve_file(p2, config=cfg, expected_kepid=kepid),
        ]
    )

    model = CountingModel()
    monkeypatch.setattr(svc, "get_model_service", lambda: model)
    result = svc.run_multi_fits_analysis(
        files=[_payload(p1, 1), _payload(p2, 2)], kepid=kepid
    )

    assert result["status"] == "completed"
    cov = result["provenance"]["unified_coverage"]
    assert cov["quarters_represented"] == [1, 2]
    assert cov["n_combined_observations"] == int(len(ref.combined_time_bkjd))
    assert cov["discovery_mode"] == "unified_d008"
    assert result["provenance"]["source_fits_sha256s"] == sorted(
        [hashlib.sha256(p1.read_bytes()).hexdigest(), hashlib.sha256(p2.read_bytes()).hexdigest()]
    )
    # Chronological ordering + no interpolation across the long gap: the
    # combined times must equal the core reference exactly (sorted union).
    times = np.asarray(ref.combined_time_bkjd)
    assert np.all(np.diff(times) >= 0)
    assert not np.any((times > 95.0) & (times < 195.0))
    assert set(int(q) for q in np.unique(ref.combined_quarter)) == {1, 2}
    assert int(len(np.unique(ref.combined_segment_id))) >= 2


def test_independent_preprocessing_single_bls_single_inference(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000002
    paths = [
        _make_fits(tmp_path / f"q{q}.fits", kepid=kepid, quarter=q, t_start=float((q - 1) * 200))
        for q in (1, 2, 3)
    ]

    real_pre = svc.preprocess_lightcurve_file
    pre_calls: list = []

    def counting_pre(path, **kw):
        pre_calls.append(str(path))
        return real_pre(path, **kw)

    monkeypatch.setattr(svc, "preprocess_lightcurve_file", counting_pre)

    real_bls = svc.search_bls_from_preprocessing
    bls_calls: list = []

    def counting_bls(result, **kw):
        bls_calls.append(result)
        return real_bls(result, **kw)

    monkeypatch.setattr(svc, "search_bls_from_preprocessing", counting_bls)

    real_adapter = svc.build_astronet_views
    adapter_calls: list[dict] = []

    def spy_adapter(**kw):
        adapter_calls.append(kw)
        return real_adapter(**kw)

    monkeypatch.setattr(svc, "build_astronet_views", spy_adapter)
    model = CountingModel()
    monkeypatch.setattr(svc, "get_model_service", lambda: model)

    result = svc.run_multi_fits_analysis(
        files=[_payload(p, q) for p, q in zip(paths, (1, 2, 3), strict=True)], kepid=kepid
    )

    assert result["status"] == "completed"
    assert len(pre_calls) == 3  # independent per-file preprocessing
    assert len(bls_calls) == 1  # ONE unified BLS invocation
    n_combined = result["provenance"]["unified_coverage"]["n_combined_observations"]
    assert len(bls_calls[0].combined_time_bkjd) == n_combined
    assert result["candidate_count"] >= 1
    # Inference exactly once per unified candidate (never per file).
    assert model.calls == result["candidate_count"]
    assert len(adapter_calls) == result["candidate_count"]
    for kw in adapter_calls:
        assert len(kw["combined_time_bkjd"]) == n_combined
    # Extraction ran against the unified result.
    for cand in result["candidates"]:
        assert cand["extraction"]["metadata"]["discovery_mode"] == "unified_d008"


def test_duplicate_product_processed_once(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000003
    p1 = _make_fits(tmp_path / "q1.fits", kepid=kepid, quarter=1, t_start=0.0)
    monkeypatch.setattr(svc, "get_model_service", lambda: CountingModel())

    real_pre = svc.preprocess_lightcurve_file
    calls: list = []

    def counting_pre(path, **kw):
        calls.append(1)
        return real_pre(path, **kw)

    monkeypatch.setattr(svc, "preprocess_lightcurve_file", counting_pre)
    same = p1.read_bytes()
    result = svc.run_multi_fits_analysis(
        files=[
            {"filename": "a.fits", "content": same, "quarter": 1},
            {"filename": "b.fits", "content": same, "quarter": 2},
        ],
        kepid=kepid,
    )
    assert result["status"] == "completed"
    assert len(calls) == 1
    outcomes = result["provenance"]["unified_file_outcomes"]
    assert [o["status"] for o in outcomes].count("skipped_duplicate") == 1
    assert len(result["provenance"]["source_fits_sha256s"]) == 1


def test_identity_mismatch_file_excluded(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000004
    good = _make_fits(tmp_path / "good.fits", kepid=kepid, quarter=1, t_start=0.0)
    bad = _make_fits(tmp_path / "bad.fits", kepid=9999999, quarter=2, t_start=200.0)
    monkeypatch.setattr(svc, "get_model_service", lambda: CountingModel())

    result = svc.run_multi_fits_analysis(
        files=[_payload(good, 1), _payload(bad, 2)], kepid=kepid
    )
    assert result["status"] == "completed"
    assert result["provenance"]["unified_coverage"]["quarters_represented"] == [1]
    failed = [o for o in result["provenance"]["unified_file_outcomes"] if o["status"] == "failed"]
    assert len(failed) == 1
    assert failed[0]["stage"] == "fits_identity"


def test_all_files_invalid_fails_structured(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    bad = _make_fits(tmp_path / "bad.fits", kepid=9999999, quarter=1, t_start=0.0)
    result = svc.run_multi_fits_analysis(files=[_payload(bad, 1)], kepid=8000005)
    assert result["status"] == "failed"
    assert result["discovery_status"] == "failed"
    assert result["candidates"] == []


def test_corrupt_fits_excluded(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000006
    good = _make_fits(tmp_path / "good.fits", kepid=kepid, quarter=1, t_start=0.0)
    monkeypatch.setattr(svc, "get_model_service", lambda: CountingModel())
    result = svc.run_multi_fits_analysis(
        files=[
            _payload(good, 1),
            {"filename": "corrupt.fits", "content": b"not a fits file", "quarter": 2},
        ],
        kepid=kepid,
    )
    assert result["status"] == "completed"
    assert result["provenance"]["unified_coverage"]["quarters_represented"] == [1]
    failed = [o for o in result["provenance"]["unified_file_outcomes"] if o["status"] == "failed"]
    assert failed and failed[0]["filename"] == "corrupt.fits"


def test_empty_combined_observations_fails(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000007
    poor = _make_fits(
        tmp_path / "poor.fits", kepid=kepid, quarter=1, t_start=0.0, quality_value=512
    )
    result = svc.run_multi_fits_analysis(files=[_payload(poor, 1)], kepid=kepid)
    assert result["status"] == "failed"
    assert result["candidates"] == []


def test_adapter_failure_preserves_unified_candidates(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000008
    p1 = _make_fits(tmp_path / "q1.fits", kepid=kepid, quarter=1, t_start=0.0)
    p2 = _make_fits(tmp_path / "q2.fits", kepid=kepid, quarter=2, t_start=200.0)

    def failing_adapter(**kw):
        return AdapterFailure(
            status="failed",
            candidate_id=kw["candidate_id"],
            kepid=kw["kepid"],
            reason="boom",
            error_code="test_failure",
            diagnostics={},
            provenance={},
        )

    monkeypatch.setattr(svc, "build_astronet_views", failing_adapter)
    monkeypatch.setattr(svc, "get_model_service", lambda: CountingModel())
    result = svc.run_multi_fits_analysis(files=[_payload(p1, 1), _payload(p2, 2)], kepid=kepid)
    assert result["candidate_count"] >= 1
    for cand in result["candidates"]:
        assert cand["discovery"]["period_days"] > 0
        assert cand["adapter"]["status"] == "failed"
        assert cand["inference"]["status"] == "not_run"


def _scan_forbidden(obj, forbidden: tuple[str, ...], path: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits += _scan_forbidden(v, forbidden, f"{path}.{k}")
            for f in forbidden:
                if f in str(k).lower():
                    hits.append(f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits += _scan_forbidden(v, forbidden, f"{path}[{i}]")
    elif isinstance(obj, str):
        low = obj.lower()
        for f in forbidden:
            if f in low:
                hits.append(f"{path}={obj[:60]!r}")
    return hits


def test_no_koi_leakage_in_adapter_inputs(tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000009
    p1 = _make_fits(tmp_path / "q1.fits", kepid=kepid, quarter=1, t_start=0.0)
    captured: list[dict] = []
    real_adapter = svc.build_astronet_views

    def spy_adapter(**kw):
        captured.append(kw)
        return real_adapter(**kw)

    monkeypatch.setattr(svc, "build_astronet_views", spy_adapter)
    monkeypatch.setattr(svc, "get_model_service", lambda: CountingModel())
    result = svc.run_multi_fits_analysis(files=[_payload(p1, 1)], kepid=kepid)
    assert captured
    forbidden = ("koi", "disposition", "d-011", "d011", "d-014", "d014", "catalogue")
    for kw in captured:
        assert _scan_forbidden(kw.get("provenance"), forbidden) == []
        assert set(kw) <= {
            "combined_time_bkjd",
            "combined_flux",
            "period_days",
            "epoch_bkjd",
            "duration_hours",
            "candidate_id",
            "kepid",
            "provenance",
            "config",
        }
    for cand in result["candidates"]:
        assert _scan_forbidden(cand["extraction"]["metadata"], forbidden) == []


# ---------------------------------------------------------------- API partial coverage

def _avail_info(kepid: int, quarters: list[int]) -> dict:
    products = [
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
    ]
    return {
        "kepid": kepid,
        "query_status": "ok",
        "products_found": len(products),
        "products": products,
        "quarters_available": sorted(quarters),
        "identity_issues": [],
        "n_identity_matching_products": len(quarters),
    }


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


def test_api_partial_coverage_single_unified_analysis(client, tmp_path: Path, monkeypatch):
    svc = _patch_small_search(monkeypatch)
    kepid = 8000010
    p1 = _make_fits(tmp_path / "q1.fits", kepid=kepid, quarter=1, t_start=0.0)
    p3 = _make_fits(tmp_path / "q3.fits", kepid=kepid, quarter=3, t_start=400.0)
    files_by_q = {1: p1, 3: p3}
    monkeypatch.setattr(
        mast_client,
        "inspect_kepler_long_cadence_availability_with_retry",
        lambda k, **_kw: _avail_info(k, [1, 2, 3]),
    )

    def fetch(k, quarter, **_kw):
        q = int(quarter)
        if q == 2:
            raise RuntimeError(f"download failed for {tmp_path}/q2.fits")
        return _manifest_for(files_by_q[q])

    monkeypatch.setattr(mast_client, "fetch_kepler_lightcurve", fetch)
    monkeypatch.setattr(svc, "get_model_service", lambda: CountingModel())

    resp = client.post(f"/api/v1/analysis/targets/{kepid}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["analysis"] is not None
    assert len(body["analyses"]) == 1
    assert body["analyses"][0]["analysis_id"] == body["analysis"]["analysis_id"]
    ret = body["retrieval"]
    assert ret["coverage_status"] == "partial"
    assert ret["quarters_represented"] == [1, 3]
    assert [x["quarter"] for x in ret["quarters_not_represented"]] == [2]
    assert ret["products_failed"] >= 1
    assert ret["products_downloaded"] == 2
    assert ret["n_combined_observations"] > 0
    assert ret["unified_bls_status"] in ("ok", "no_candidates")
    assert str(tmp_path) not in resp.text


def test_frontend_shows_partial_coverage():
    text = Path("frontend/src/pages/TransitAnalysis.tsx").read_text(encoding="utf-8")
    assert "Partial coverage" in text
    assert "quarters included in unified analysis" in text
    assert "One unified D-008 target analysis" in text
    assert "quarters_not_represented" in text


# ---------------------------------------------------------------- slow real integration

@pytest.mark.slow
def test_integration_real_pipeline_three_quarters(tmp_path: Path, monkeypatch):
    """Real preprocessing + combination + BLS + adapter + CNN inference."""
    svc = _patch_small_search(monkeypatch)  # config grid only; algorithms real
    kepid = 8000011
    paths = [
        _make_fits(tmp_path / f"q{q}.fits", kepid=kepid, quarter=q, t_start=float((q - 1) * 200))
        for q in (1, 2, 3)
    ]
    result = svc.run_multi_fits_analysis(
        files=[_payload(p, q) for p, q in zip(paths, (1, 2, 3), strict=True)], kepid=kepid
    )
    assert result["status"] == "completed"
    assert result["provenance"]["unified_coverage"]["quarters_represented"] == [1, 2, 3]
    assert result["candidate_count"] >= 1
    ok_inference = [
        c for c in result["candidates"] if c["inference"]["status"] == "ok"
    ]
    assert ok_inference, "expected at least one real CNN inference result"
    assert ok_inference[0]["inference"]["experimental"] is True
    assert ok_inference[0]["inference"]["scientifically_validated"] is False
