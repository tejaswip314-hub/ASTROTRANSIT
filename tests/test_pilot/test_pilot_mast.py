from __future__ import annotations

import pytest

from astrotransit.data.mast_client import (
    DownloadAuthorizationError,
    download_product,
    inspect_kepler_long_cadence_availability,
    require_download_authorization,
)


def test_download_authorization_gate_blocks_without_flag(tmp_path):
    with pytest.raises(DownloadAuthorizationError, match="explicit authorization required"):
        download_product("mast:KOI/abc.fits", tmp_path / "x.fits", authorized=False)


def test_require_download_authorization():
    with pytest.raises(DownloadAuthorizationError):
        require_download_authorization(False, action="test")
    require_download_authorization(True, action="test")


def test_inspect_availability_uses_query_and_handles_missing(monkeypatch):
    # mock query to avoid network
    from astrotransit.data import mast_client

    def fake_query(kepid, radius_deg=0.001):
        raise LookupError("no products")

    monkeypatch.setattr(mast_client, "query_kepler_long_cadence", fake_query)
    res = inspect_kepler_long_cadence_availability(123)
    assert res["kepid"] == 123
    assert res["query_status"] == "error"
    assert res["products_found"] == 0


def test_inspect_availability_parses_products(monkeypatch):
    from astrotransit.data import mast_client

    class Row(dict):
        pass

    class Table(list):
        pass

    rows = Table(
        [
            Row(
                obs_id="o1",
                productFilename="kplr000000999-2009166043257_llc.fits",
                dataURI="mast:KEPLER/kplr000000999-2009166043257_llc.fits",
                description="KPLR Q1",
                size=100,
                productType="SCIENCE",
                productSubGroupDescription="LLC",
            ),
            Row(
                obs_id="o2",
                productFilename="kplr000000999-2009259160929_llc.fits",
                dataURI="mast:KEPLER/kplr000000999-2009259160929_llc.fits",
                description="KPLR Q2",
                size=200,
                productType="SCIENCE",
                productSubGroupDescription="LLC",
            ),
        ]
    )
    monkeypatch.setattr(mast_client, "query_kepler_long_cadence", lambda *a, **k: rows)
    res = inspect_kepler_long_cadence_availability(999)
    assert res["query_status"] == "ok"
    assert res["products_found"] == 2
    assert res["quarters_available"] == [1, 2]
    assert res["products"][0]["dataURI"] == "mast:KEPLER/kplr000000999-2009166043257_llc.fits"