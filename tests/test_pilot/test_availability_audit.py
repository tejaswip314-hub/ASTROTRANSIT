from __future__ import annotations

import json

from astrotransit.pilot.availability_audit import audit_availability_manifest


def _prod(
    quarter,
    kepid=100000001,
    uri=None,
    fname=None,
    obs="o",
    ptype="SCIENCE",
    sub="LLC",
    size=100,
):
    kid = f"{int(kepid):09d}"
    return {
        "dataURI": uri or f"mast:KEPLER/kplr{kid}-q{quarter}_llc.fits",
        "productFilename": fname or f"kplr{kid}-2020000000000_llc.fits",
        "obs_id": obs,
        "productType": ptype,
        "productSubGroupDescription": sub,
        "quarter": quarter,
        "size": size,
    }


def _entry(kepid, status="ok", products=None):
    prods = products if products is not None else [_prod(1, kepid=kepid)]
    return {
        "kepid": kepid,
        "query_status": status,
        "products": prods,
        "products_found": len(prods),
        "quarters_available": [],
    }


def _write_manifest(tmp_path, results):
    p = tmp_path / "m.json"
    p.write_text(
        json.dumps({"manifest_type": "mast_availability", "results": results}),
        encoding="utf-8",
    )
    return p


def test_30_successful_targets(tmp_path):
    results = [
        _entry(
            1000 + i,
            "ok",
            [
                _prod(1, kepid=1000 + i, uri=f"mast:{i}-q1"),
                _prod(2, kepid=1000 + i, uri=f"mast:{i}-q2"),
            ],
        )
        for i in range(30)
    ]
    report = audit_availability_manifest(_write_manifest(tmp_path, results))
    s = report["summary"]
    assert s["total_targets"] == 30
    assert s["unique_kepids"] == 30
    assert s["query_status_counts"]["ok"] == 30
    assert s["query_status_counts"]["error"] == 0
    assert all(r["n_distinct_quarters"] == 2 for r in report["per_target"])


def test_failed_query(tmp_path):
    results = [_entry(1, "ok"), _entry(2, "error", [])]
    results[1]["error"] = "timeout"
    report = audit_availability_manifest(_write_manifest(tmp_path, results))
    assert report["summary"]["query_status_counts"]["error"] == 1
    assert report["summary"]["query_status_counts"]["ok"] == 1


def test_missing_target_record_malformed(tmp_path):
    # target entry missing kepid / malformed
    results = [{"query_status": "ok", "products": [_prod(1, kepid=1)]}]
    report = audit_availability_manifest(_write_manifest(tmp_path, results))
    assert report["summary"]["targets_with_malformed_or_inconsistent_records"] == 1
    assert any(
        i["type"] == "malformed_kepid" for r in report["per_target"] for i in r["record_issues"]
    )


def test_multiple_products_one_quarter_counted_separately(tmp_path):
    prods = [
        _prod(3, kepid=1, uri="mast:a"),
        _prod(3, kepid=1, uri="mast:b"),
        _prod(4, kepid=1, uri="mast:c"),
    ]
    report = audit_availability_manifest(_write_manifest(tmp_path, [_entry(1, "ok", prods)]))
    r = report["per_target"][0]
    assert r["n_llc_science_products"] == 3
    assert r["n_distinct_quarters"] == 2  # Q3 and Q4
    assert r["duplicate_target_quarter_counts"] == [{"quarter": "3", "product_count": 2}]


def test_missing_quarter_metadata(tmp_path):
    p = _prod(None, kepid=1, uri="mast:noq")
    p["quarter"] = None
    report = audit_availability_manifest(_write_manifest(tmp_path, [_entry(1, "ok", [p])]))
    r = report["per_target"][0]
    assert r["missing_quarter_product_count"] == 1
    assert report["summary"]["targets_with_missing_quarter_metadata"] == 1


def test_duplicate_products(tmp_path):
    p = _prod(1, kepid=1, uri="mast:same", fname="kplr000000001-2020000000000_llc.fits", obs="o1")
    report = audit_availability_manifest(_write_manifest(tmp_path, [_entry(1, "ok", [p, dict(p)])]))
    r = report["per_target"][0]
    assert r["duplicate_product_count"] == 1
    assert report["summary"]["targets_with_duplicate_products"] == 1


def test_unexpected_product_types(tmp_path):
    prods = [
        _prod(1, kepid=1, uri="mast:ok"),
        _prod(2, kepid=1, uri="mast:bad", ptype="SCIENCE", sub="SLC"),
    ]
    report = audit_availability_manifest(_write_manifest(tmp_path, [_entry(1, "ok", prods)]))
    r = report["per_target"][0]
    assert r["unexpected_product_count"] == 1
    assert r["n_llc_science_products"] == 1
    assert report["summary"]["targets_with_unexpected_products"] == 1


def test_malformed_records_not_silently_discarded(tmp_path):
    results = [
        _entry(1, "ok"),
        "not-an-object",
        {"kepid": 2, "query_status": "ok", "products": "bad"},
    ]
    report = audit_availability_manifest(_write_manifest(tmp_path, results))
    assert report["summary"]["total_targets"] == 3
    assert report["summary"]["targets_with_malformed_or_inconsistent_records"] >= 2


def test_zero_product_targets(tmp_path):
    report = audit_availability_manifest(_write_manifest(tmp_path, [_entry(1, "ok", [])]))
    r = report["per_target"][0]
    assert r["zero_usable_llc_products"] is True
    assert report["summary"]["targets_with_zero_usable_llc_products"] == 1


def test_deterministic_audit_results(tmp_path):
    results = [
        _entry(2, "ok", [_prod(1, kepid=2, uri="mast:2")]),
        _entry(1, "ok", [_prod(1, kepid=1, uri="mast:1")]),
    ]
    p = _write_manifest(tmp_path, results)
    r1 = audit_availability_manifest(p, audit_timestamp_utc="2026-11-28T00:00:00Z")
    r2 = audit_availability_manifest(p, audit_timestamp_utc="2026-11-28T00:00:00Z")
    assert r1 == r2
    assert [r["kepid"] for r in r1["per_target"]] == [1, 2]

def test_identity_mismatch_three_real_examples(tmp_path):
    # Regression: manifest had cross-target products associated with requested KEPID.
    results = [
        _entry(
            10748393,
            "ok",
            [
                _prod(
                    4,
                    kepid=10748393,
                    fname="kplr010748393-2010078095331_llc.fits",
                    uri="mast:KEPLER/kplr010748393-2010078095331_llc.fits",
                ),
                _prod(
                    4,
                    kepid=10748390,
                    fname="kplr010748390-2010078095331_llc.fits",
                    uri="mast:KEPLER/kplr010748390-2010078095331_llc.fits",
                ),
            ],
        ),
        _entry(
            12643589,
            "ok",
            [
                _prod(
                    10,
                    kepid=12643589,
                    fname="kplr012643589-2011271113734_llc.fits",
                    uri="mast:KEPLER/kplr012643589-2011271113734_llc.fits",
                ),
                _prod(
                    10,
                    kepid=12643582,
                    fname="kplr012643582-2011271113734_llc.fits",
                    uri="mast:KEPLER/kplr012643582-2011271113734_llc.fits",
                ),
            ],
        ),
        _entry(
            5796186,
            "ok",
            [
                _prod(
                    4,
                    kepid=5796186,
                    fname="kplr005796186-2010078095331_llc.fits",
                    uri="mast:KEPLER/kplr005796186-2010078095331_llc.fits",
                ),
                _prod(
                    4,
                    kepid=5796185,
                    fname="kplr005796185-2010078095331_llc.fits",
                    uri="mast:KEPLER/kplr005796185-2010078095331_llc.fits",
                ),
            ],
        ),
    ]
    report = audit_availability_manifest(_write_manifest(tmp_path, results))
    s = report["summary"]
    assert s["product_identity_status_counts"]["mismatch"] == 3
    assert s["product_identity_status_counts"]["match"] == 3
    assert s["targets_with_identity_issues"] == 3
    # mismatched products must not count as requested-target usable LLC or quarter duplicates
    assert s["targets_with_duplicate_target_quarters"] == 0
    for r in report["per_target"]:
        assert r["n_llc_science_products"] == 1
        assert r["n_distinct_quarters"] == 1
        assert len(r["identity_issues"]) == 1
        assert r["identity_issues"][0]["status"] == "mismatch"


def test_identity_missing_unparseable_conflicting(tmp_path):
    bad_missing = _prod(1, kepid=1)
    bad_missing["productFilename"] = "weird.fits"
    bad_missing["dataURI"] = "mast:unknown"
    conflicting = _prod(1, kepid=1)
    conflicting["productFilename"] = "kplr000000001-2020000000000_llc.fits"
    conflicting["dataURI"] = "mast:KEPLER/kplr000000002-2020000000000_llc.fits"
    report = audit_availability_manifest(
        _write_manifest(tmp_path, [_entry(1, "ok", [bad_missing, conflicting])])
    )
    r = report["per_target"][0]
    statuses = {i["status"] for i in r["identity_issues"]}
    assert statuses == {"missing_or_unparseable_identity", "conflicting_identity"}
    assert r["n_llc_science_products"] == 0


def test_mast_parser_flags_identity_mismatch(monkeypatch):
    from astrotransit.data import mast_client

    class Row(dict):
        pass

    class Table(list):
        pass

    rows = Table(
        [
            Row(
                obs_id="o1",
                productFilename="kplr000000001-2020000000000_llc.fits",
                dataURI="mast:KEPLER/kplr000000001-2020000000000_llc.fits",
                description="KPLR Q1",
                size=100,
                productType="SCIENCE",
                productSubGroupDescription="LLC",
            ),
            Row(
                obs_id="o2",
                productFilename="kplr000000002-2020000000000_llc.fits",
                dataURI="mast:KEPLER/kplr000000002-2020000000000_llc.fits",
                description="KPLR Q1",
                size=100,
                productType="SCIENCE",
                productSubGroupDescription="LLC",
            ),
        ]
    )
    monkeypatch.setattr(mast_client, "query_kepler_long_cadence", lambda *a, **k: rows)
    res = mast_client.inspect_kepler_long_cadence_availability(1)
    assert res["products_found"] == 2
    assert res["n_identity_matching_products"] == 1
    assert len(res["identity_issues"]) == 1
    assert res["identity_issues"][0]["identity_status"] == "mismatch"
    assert res["quarters_available"] == [1]
