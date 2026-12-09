from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astrotransit.pilot.acquisition import (
    AcquisitionError,
    build_acquisition_plan,
    execute_acquisition_plan,
    verify_download_manifest_integrity,
    verify_fits_for_product,
)
from astrotransit.pilot.manifests import atomic_write_json


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _make_fits(path: Path, *, kepid: int, quarter: int, n: int = 80) -> Path:
    cols = [
        fits.Column(name="TIME", format="D", array=np.linspace(100.0, 110.0, n)),
        fits.Column(name="PDCSAP_FLUX", format="D", array=np.full(n, 1000.0)),
        fits.Column(name="PDCSAP_FLUX_ERR", format="D", array=np.full(n, 1.0)),
        fits.Column(name="SAP_FLUX", format="D", array=np.full(n, 1000.0)),
        fits.Column(name="SAP_FLUX_ERR", format="D", array=np.full(n, 1.0)),
        fits.Column(name="SAP_QUALITY", format="J", array=np.zeros(n, dtype=np.int32)),
    ]
    table = fits.BinTableHDU.from_columns(cols, name="LIGHTCURVE")
    table.header["QUARTER"] = quarter
    table.header["KEPLERID"] = kepid
    table.header["TIMEDEL"] = 0.0204
    primary = fits.PrimaryHDU()
    primary.header["KEPLERID"] = kepid
    fits.HDUList([primary, table]).writeto(path, overwrite=True)
    return path


def _selection(tmp_path: Path, kepids: list[int]) -> Path:
    p = tmp_path / "selection.json"
    atomic_write_json(
        p,
        {
            "schema_version": "1.0",
            "manifest_type": "pilot_selection",
            "created_utc": "2026-11-28T00:00:00Z",
            "targets": [{"kepid": k} for k in kepids],
            "summary": {"n_targets": len(kepids), "selected_kepids": len(kepids)},
        },
    )
    return p


def _availability(tmp_path: Path, results: list[dict]) -> Path:
    p = tmp_path / "availability.json"
    atomic_write_json(
        p,
        {
            "schema_version": "1.0",
            "manifest_type": "mast_availability",
            "created_utc": "2026-11-28T00:00:00Z",
            "results": results,
        },
    )
    return p


def _product(kepid: int, quarter: int, *, obs="o", fname=None, uri=None, ptype="SCIENCE", sub="LLC", size=100):  # noqa: E501
    kid = f"{int(kepid):09d}"
    return {
        "obs_id": obs,
        "productFilename": fname or f"kplr{kid}-2020000000000_llc.fits",
        "dataURI": uri or f"mast:KEPLER/kplr{kid}-2020000000000_llc.fits",
        "description": f"KPLR Q{quarter}",
        "size": size,
        "productType": ptype,
        "productSubGroupDescription": sub,
        "quarter": quarter,
    }


def test_build_plan_rejects_invalid_selection(tmp_path: Path):
    sel = tmp_path / "sel.json"
    atomic_write_json(sel, {"targets": [{"kepid": 1}]})
    avail = _availability(tmp_path, [])
    with pytest.raises(AcquisitionError):
        build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501


def test_plan_excludes_identity_mismatch_and_duplicate_quarters(tmp_path: Path):
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = []
    for k in kepids:
        prods = [_product(k, 1, obs=f"o{k}-1")]
        if k == 1:
            prods.append(_product(999999999, 1, obs="bad", fname="kplr999999999-2020000000000_llc.fits", uri="mast:KEPLER/kplr999999999-2020000000000_llc.fits"))  # noqa: E501
            prods.append(_product(k, 1, obs=f"o{k}-2", fname="kplr000000001-2021000000000_llc.fits", uri="mast:KEPLER/kplr000000001-2021000000000_llc.fits"))  # noqa: E501
        results.append({"kepid": k, "query_status": "ok", "products": prods, "products_found": len(prods)})  # noqa: E501
    avail = _availability(tmp_path, results)
    plan = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501
    planned_k1 = [p for p in plan["planned_products"] if p["requested_kepid"] == 1 and p["quarter"] == 1]  # noqa: E501
    assert len(planned_k1) == 1
    assert "2021000000000" in planned_k1[0]["productFilename"]
    reasons = [e.get("reason") for e in plan["excluded_products"] if e.get("requested_kepid") == 1]
    assert "identity_mismatch" in reasons
    assert "duplicate_target_quarter_not_selected" in reasons


def test_plan_is_deterministic(tmp_path: Path):
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = [{"kepid": k, "query_status": "ok", "products": [_product(k, 1)], "products_found": 1} for k in kepids]  # noqa: E501
    avail = _availability(tmp_path, results)
    p1 = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path, created_utc="2026-11-29T00:00:00Z")  # noqa: E501
    p2 = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path, created_utc="2026-11-29T00:00:00Z")  # noqa: E501
    assert p1["planned_products"] == p2["planned_products"]
    assert p1["summary"] == p2["summary"]


def test_verify_fits_detects_wrong_kepid_and_quarter(tmp_path: Path):
    f = _make_fits(tmp_path / "x.fits", kepid=1, quarter=2)
    ok = verify_fits_for_product(f, requested_kepid=1, expected_quarter=2)
    assert ok["checks"]["all_ok"] is True
    bad_k = verify_fits_for_product(f, requested_kepid=2, expected_quarter=2)
    assert bad_k["checks"]["header_kepid_matches"] is False
    bad_q = verify_fits_for_product(f, requested_kepid=1, expected_quarter=3)
    assert bad_q["checks"]["header_quarter_matches"] is False


def test_execute_acquisition_downloads_and_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: E501
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = []
    for k in kepids:
        results.append({"kepid": k, "query_status": "ok", "products": [_product(k, 1, size=0)], "products_found": 1})  # noqa: E501
    avail = _availability(tmp_path, results)
    plan = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, plan)

    def fake_get(url, params=None, timeout=None, stream=False):
        uri = params.get("uri")
        # find matching product
        prod = next(p for p in plan["planned_products"] if p["dataURI"] == uri)
        src = tmp_path / "src.fits"
        _make_fits(src, kepid=int(prod["requested_kepid"]), quarter=int(prod["quarter"]))
        data = src.read_bytes()

        class R:
            status_code = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def iter_content(self, chunk_size=1024*1024):
                yield data
            @property
            def text(self):
                return ""
        return R()

    import astrotransit.pilot.acquisition as acq
    monkeypatch.setattr(acq.requests, "get", fake_get)
    dm_path = tmp_path / "dm.json"
    raw_dir = tmp_path / "raw"
    manifest = execute_acquisition_plan(plan_path=plan_path, raw_dir=raw_dir, download_manifest_path=dm_path, authorized=True)  # noqa: E501
    assert manifest["summary"]["n_verified"] == 30
    assert manifest["summary"]["n_failed"] == 0
    for rec in manifest["products"]:
        assert Path(rec["local_path"]).exists()
        assert rec["fits_validation"]["checks"]["all_ok"] is True


def test_execute_acquisition_resumes_and_reuses_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: E501
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = [{"kepid": k, "query_status": "ok", "products": [_product(k, 1, size=0)], "products_found": 1} for k in kepids]  # noqa: E501
    avail = _availability(tmp_path, results)
    plan = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, plan)
    calls = {"n": 0}

    def fake_get(url, params=None, timeout=None, stream=False):
        calls["n"] += 1
        uri = params.get("uri")
        prod = next(p for p in plan["planned_products"] if p["dataURI"] == uri)
        src = tmp_path / f"src{calls['n']}.fits"
        _make_fits(src, kepid=int(prod["requested_kepid"]), quarter=int(prod["quarter"]))
        data = src.read_bytes()
        class R:
            status_code = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def iter_content(self, chunk_size=1024*1024): yield data
            text = ""
        return R()

    import astrotransit.pilot.acquisition as acq
    monkeypatch.setattr(acq.requests, "get", fake_get)
    dm_path = tmp_path / "dm.json"
    raw_dir = tmp_path / "raw"
    execute_acquisition_plan(plan_path=plan_path, raw_dir=raw_dir, download_manifest_path=dm_path, authorized=True)  # noqa: E501
    first = calls["n"]
    execute_acquisition_plan(plan_path=plan_path, raw_dir=raw_dir, download_manifest_path=dm_path, authorized=True)  # noqa: E501
    assert calls["n"] == first  # reused, no new downloads


def test_manifest_tampering_detected(tmp_path: Path):
    dm = tmp_path / "dm.json"
    atomic_write_json(dm, {"schema_version": "1.0", "manifest_type": "pilot_download_manifest", "products": []})  # noqa: E501
    ok = verify_download_manifest_integrity(dm)
    assert ok["ok"] is True
    bad = verify_download_manifest_integrity(dm, expected_sha256="0" * 64)
    assert bad["ok"] is False
    assert "sha256_mismatch" in bad["errors"]


def test_download_retry_on_transient_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = [{"kepid": k, "query_status": "ok", "products": [_product(k, 1, size=0)], "products_found": 1} for k in kepids]  # noqa: E501
    avail = _availability(tmp_path, results)
    plan = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, plan)
    calls = {"n": 0}

    def fake_get(url, params=None, timeout=None, stream=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("transient")
        uri = params.get("uri")
        prod = next(p for p in plan["planned_products"] if p["dataURI"] == uri)
        src = tmp_path / f"src{calls['n']}.fits"
        _make_fits(src, kepid=int(prod["requested_kepid"]), quarter=int(prod["quarter"]))
        data = src.read_bytes()
        class R:
            status_code = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def iter_content(self, chunk_size=1024*1024): yield data
            text = ""
        return R()

    import astrotransit.pilot.acquisition as acq
    monkeypatch.setattr(acq.requests, "get", fake_get)
    dm_path = tmp_path / "dm.json"
    manifest = execute_acquisition_plan(
        plan_path=plan_path, raw_dir=tmp_path / "raw", download_manifest_path=dm_path,
        authorized=True, max_attempts=2, backoff_base_seconds=0, sleep_fn=lambda _: None,
    )
    assert manifest["summary"]["n_verified"] == 30
    rec = next(r for r in manifest["products"] if len(r.get("retry_history", [])) > 1)
    assert rec["retry_history"][0]["status"] == "error"


def test_corrupted_fits_not_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = [{"kepid": k, "query_status": "ok", "products": [_product(k, 1, size=0)], "products_found": 1} for k in kepids]  # noqa: E501
    avail = _availability(tmp_path, results)
    plan = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, plan)

    def fake_get(url, params=None, timeout=None, stream=False):
        class R:
            status_code = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def iter_content(self, chunk_size=1024*1024): yield b"not a fits"
            text = ""
        return R()

    import astrotransit.pilot.acquisition as acq
    monkeypatch.setattr(acq.requests, "get", fake_get)
    dm_path = tmp_path / "dm.json"
    manifest = execute_acquisition_plan(
        plan_path=plan_path, raw_dir=tmp_path / "raw", download_manifest_path=dm_path, authorized=True,  # noqa: E501
    )
    assert manifest["summary"]["n_verified"] == 0
    assert manifest["summary"]["n_failed"] == 30
    assert all(r["download_status"] == "verification_failed" for r in manifest["products"])


def test_existing_file_collision_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kepids = list(range(1, 31))
    sel = _selection(tmp_path, kepids)
    results = [{"kepid": k, "query_status": "ok", "products": [_product(k, 1, size=0)], "products_found": 1} for k in kepids]  # noqa: E501
    avail = _availability(tmp_path, results)
    plan = build_acquisition_plan(selection_manifest_path=sel, availability_manifest_path=avail, output_dir=tmp_path)  # noqa: E501
    plan_path = tmp_path / "plan.json"
    atomic_write_json(plan_path, plan)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    # create existing bad/colliding file for first product
    p0 = plan["planned_products"][0]
    bad = raw_dir / p0["productFilename"]
    bad.write_bytes(b"BAD")
    orig = bad.read_bytes()

    def fake_get(url, params=None, timeout=None, stream=False):
        uri = params.get("uri")
        prod = next(p for p in plan["planned_products"] if p["dataURI"] == uri)
        src = tmp_path / f"src_{prod['requested_kepid']}.fits"
        _make_fits(src, kepid=int(prod["requested_kepid"]), quarter=int(prod["quarter"]))
        data = src.read_bytes()
        class R:
            status_code = 200
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def iter_content(self, chunk_size=1024*1024): yield data
            text = ""
        return R()

    import astrotransit.pilot.acquisition as acq
    monkeypatch.setattr(acq.requests, "get", fake_get)
    dm_path = tmp_path / "dm.json"
    manifest = execute_acquisition_plan(
        plan_path=plan_path, raw_dir=raw_dir, download_manifest_path=dm_path, authorized=True,
    )
    rec0 = next(r for r in manifest["products"] if r["productFilename"] == p0["productFilename"])
    assert rec0["status"] == "failed"
    assert rec0["download_status"] == "existing_file_failed_verification"
    assert bad.read_bytes() == orig  # not overwritten


def test_process_local_rejects_checksum_mismatch_no_official_output(tmp_path: Path, project_root: Path):  # noqa: E501
    import subprocess
    import sys

    from astrotransit.pilot.manifests import atomic_write_json
    fits = _make_fits(tmp_path / "k.fits", kepid=12345678, quarter=1)
    koi = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    dm_path = tmp_path / "dm.json"
    atomic_write_json(dm_path, {
        "schema_version": "1.0",
        "manifest_type": "pilot_download_manifest",
        "created_utc": "2026-11-29T00:00:00Z",
        "products": [{
            "requested_kepid": 12345678, "quarter": 1, "local_path": str(fits),
            "sha256": "0" * 64, "status": "verified",
            "fits_validation": {"header_kepid": 12345678, "header_quarter": 1},
        }],
    })
    out_dir = tmp_path / "out"
    cmd = [sys.executable, str(project_root / "scripts/pilot_workflow.py"), "process-local",
           "--fits", str(fits), "--koi-catalogue", str(koi), "--out-dir", str(out_dir),
           "--download-manifest", str(dm_path)]
    res = subprocess.run(cmd, cwd=str(project_root), capture_output=True, text=True)
    assert res.returncode != 0
    assert "checksum mismatch" in (res.stdout + res.stderr).lower()
    # no official dataset files should be produced
    assert not (out_dir / "dataset_manifest.json").exists()
