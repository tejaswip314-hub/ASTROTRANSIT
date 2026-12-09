from __future__ import annotations

import pytest
from astropy.table import Table

from astrotransit.data.mast_client import (
    DownloadAuthorizationError,
    download_product,
    fetch_kepler_lightcurve,
    select_quarter,
)
from astrotransit.pilot.product_identity import (
    ProductIdentityError,
    filter_identity_matching_products,
    require_product_identity_match,
    select_downloadable_products_for_kepid,
)


def _row(kepid: int, quarter: int, *, obs="o", size=100, ptype="SCIENCE", sub="LLC"):
    kid = f"{int(kepid):09d}"
    return {
        "obs_id": obs,
        "productFilename": f"kplr{kid}-2020000000000_llc.fits",
        "dataURI": f"mast:KEPLER/kplr{kid}-2020000000000_llc.fits",
        "description": f"Kepler Q{quarter}",
        "size": size,
        "productType": ptype,
        "productSubGroupDescription": sub,
    }


def test_select_quarter_rejects_mismatched_identity():
    products = Table(
        [
            _row(10748390, 4),  # cross-target
            _row(10748393, 4),
        ]
    )
    row = select_quarter(products, 4, requested_kepid=10748393)
    assert "kplr010748393" in row["productFilename"]


def test_select_quarter_rejects_when_only_mismatch_available():
    products = Table([_row(10748390, 4)])
    with pytest.raises(LookupError, match="identity-matching"):
        select_quarter(products, 4, requested_kepid=10748393)


def test_select_quarter_rejects_conflicting_filename_uri():
    products = Table(
        [
            {
                "obs_id": "o1",
                "productFilename": "kplr000000001-2020000000000_llc.fits",
                "dataURI": "mast:KEPLER/kplr000000002-2020000000000_llc.fits",
                "description": "Kepler Q1",
                "size": 100,
                "productType": "SCIENCE",
                "productSubGroupDescription": "LLC",
            }
        ]
    )
    with pytest.raises(LookupError, match="identity-matching"):
        select_quarter(products, 1, requested_kepid=1)


def test_download_product_blocks_mismatched_identity_before_network(tmp_path):
    with pytest.raises(ProductIdentityError, match="mismatch"):
        download_product(
            "mast:KEPLER/kplr010748390-2010078095331_llc.fits",
            tmp_path / "x.fits",
            authorized=True,
            requested_kepid=10748393,
            product_filename="kplr010748390-2010078095331_llc.fits",
        )


def test_download_product_blocks_conflicting_identity_before_network(tmp_path):
    with pytest.raises(ProductIdentityError, match="conflicting"):
        download_product(
            "mast:KEPLER/kplr000000002-2020000000000_llc.fits",
            tmp_path / "x.fits",
            authorized=True,
            requested_kepid=1,
            product_filename="kplr000000001-2020000000000_llc.fits",
        )


def test_download_product_blocks_missing_unparseable_identity_before_network(tmp_path):
    with pytest.raises(ProductIdentityError, match="missing_or_unparseable"):
        download_product(
            "mast:KEPLER/unknown.fits",
            tmp_path / "x.fits",
            authorized=True,
            requested_kepid=123,
            product_filename="unknown.fits",
        )


def test_download_product_blocks_kepler_like_uri_without_requested_kepid(tmp_path):
    with pytest.raises(ValueError, match="requested_kepid is required"):
        download_product(
            "mast:KEPLER/kplr000000001-2020000000000_llc.fits",
            tmp_path / "x.fits",
            authorized=True,
        )


def test_download_product_still_requires_auth_before_identity(tmp_path):
    # auth gate remains the first network-safety gate
    with pytest.raises(DownloadAuthorizationError):
        download_product(
            "mast:KEPLER/kplr010748390-2010078095331_llc.fits",
            tmp_path / "x.fits",
            authorized=False,
            requested_kepid=10748393,
            product_filename="kplr010748390-2010078095331_llc.fits",
        )


def test_fetch_kepler_lightcurve_rejects_mismatched_product(monkeypatch, tmp_path):
    from astrotransit.data import mast_client

    rows = Table(
        [
            _row(10748390, 4),  # wrong target, right quarter
        ]
    )
    monkeypatch.setattr(mast_client, "query_kepler_long_cadence", lambda *a, **k: rows)
    with pytest.raises(LookupError, match="identity-matching"):
        fetch_kepler_lightcurve(
            10748393, 4, raw_dir=tmp_path, manifest_dir=tmp_path, authorized=True
        )


def test_manifest_without_identity_annotations_is_explicitly_validated():
    # No identity_status fields: explicit revalidation should accept match and reject mismatch.
    products = [
        {
            "productFilename": "kplr010748393-2010078095331_llc.fits",
            "dataURI": "mast:KEPLER/kplr010748393-2010078095331_llc.fits",
            "quarter": 4,
        },
        {
            "productFilename": "kplr010748390-2010078095331_llc.fits",
            "dataURI": "mast:KEPLER/kplr010748390-2010078095331_llc.fits",
            "quarter": 4,
        },
    ]
    matching, rejected = filter_identity_matching_products(10748393, products)
    assert len(matching) == 1
    assert len(rejected) == 1
    assert rejected[0]["status"] == "mismatch"
    selected = select_downloadable_products_for_kepid(10748393, products)
    assert len(selected) == 1
    assert "kplr010748393" in selected[0]["productFilename"]


def test_manifest_missing_unparseable_conflicting_cannot_be_selected():
    products = [
        {"productFilename": "weird.fits", "dataURI": "mast:unknown"},
        {
            "productFilename": "kplr000000001-2020000000000_llc.fits",
            "dataURI": "mast:KEPLER/kplr000000002-2020000000000_llc.fits",
        },
        {
            "productFilename": "kplr000000001-2020000000000_llc.fits",
            "dataURI": "mast:KEPLER/kplr000000001-2020000000000_llc.fits",
        },
    ]
    selected = select_downloadable_products_for_kepid(1, products)
    assert len(selected) == 1
    assert selected[0]["productFilename"].startswith("kplr000000001")


def test_annotations_not_trusted_when_revalidating():
    # Annotation claims match but fields disagree -> must be rejected.
    product = {
        "productFilename": "kplr010748390-2010078095331_llc.fits",
        "dataURI": "mast:KEPLER/kplr010748390-2010078095331_llc.fits",
        "identity_status": "match",
        "product_kepid": 10748393,
    }
    with pytest.raises(ProductIdentityError):
        require_product_identity_match(10748393, product, source="test")
    selected = select_downloadable_products_for_kepid(10748393, [product])
    assert selected == []


def test_real_three_examples_blocked_from_download_selection():
    examples = [
        (
            10748393,
            "kplr010748393-2010078095331_llc.fits",
            "mast:KEPLER/kplr010748393-2010078095331_llc.fits",
            "kplr010748390-2010078095331_llc.fits",
            "mast:KEPLER/kplr010748390-2010078095331_llc.fits",
        ),
        (
            12643589,
            "kplr012643589-2011271113734_llc.fits",
            "mast:KEPLER/kplr012643589-2011271113734_llc.fits",
            "kplr012643582-2011271113734_llc.fits",
            "mast:KEPLER/kplr012643582-2011271113734_llc.fits",
        ),
        (
            5796186,
            "kplr005796186-2010078095331_llc.fits",
            "mast:KEPLER/kplr005796186-2010078095331_llc.fits",
            "kplr005796185-2010078095331_llc.fits",
            "mast:KEPLER/kplr005796185-2010078095331_llc.fits",
        ),
    ]
    for kepid, good_fn, good_uri, bad_fn, bad_uri in examples:
        prods = [
            {"productFilename": good_fn, "dataURI": good_uri},
            {"productFilename": bad_fn, "dataURI": bad_uri},
        ]
        selected = select_downloadable_products_for_kepid(kepid, prods)
        assert len(selected) == 1
        assert selected[0]["productFilename"] == good_fn
        with pytest.raises(ProductIdentityError, match="mismatch"):
            require_product_identity_match(kepid, prods[1], source="test")
