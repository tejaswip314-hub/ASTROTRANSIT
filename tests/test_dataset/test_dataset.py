from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from astrotransit.dataset.builder import build_dataset
from astrotransit.dataset.extraction import extract_candidate
from astrotransit.dataset.models import DatasetConfig
from astrotransit.matching.models import CandidateMatchResult, MatchEvidence
from astrotransit.preprocessing.models import PreprocessingConfig, PreprocessingResult
from astrotransit.search.models import BLSCandidate


def make_preprocessed(kepid=100, n=2000, period=10.0, epoch=100.0, duration_hours=3.0, depth=0.01):
    t = np.linspace(0, 100, n, dtype=np.float64)
    flux = np.zeros(n, dtype=np.float64)
    # inject simple transit
    dur_days = duration_hours / 24.0
    phase = ((t - epoch + 0.5 * period) % period) - 0.5 * period
    flux[np.abs(phase) < dur_days / 2] -= depth
    err = np.full(n, 0.001, dtype=np.float64)
    seg = np.zeros(n, dtype=np.int32)
    qtr = np.zeros(n, dtype=np.int32)
    quality = np.zeros(n, dtype=np.int32)
    return PreprocessingResult(
        source_path=Path(f"fake_{kepid}.fits"),
        source_sha256=f"sha-{kepid}",
        kepid=kepid,
        quarter_header=1,
        config=PreprocessingConfig(),
        time_bkjd=t,
        raw_flux=flux,
        raw_flux_err=err,
        quality=quality,
        quality_column="SAP_QUALITY",
        cadenceno=None,
        quarter=qtr,
        segment_id=seg,
        is_valid=np.ones(n, dtype=bool),
        exclusion_reason=np.array([""] * n, dtype=object),
        normalized_flux=flux,
        detrended_flux=flux,
        combined_time_bkjd=t,
        combined_flux=flux,
        combined_flux_err=err,
        combined_segment_id=seg,
        combined_quality=quality,
        combined_quarter=qtr,
        combined_cadenceno=None,
        segments=[],
        summary={},
    )


def make_candidate(kepid=100, period=10.0, epoch=100.0, duration_hours=3.0, cid="cand-1"):
    return BLSCandidate(
        candidate_id=cid,
        target_id=kepid,
        period_days=period,
        epoch_bkjd=epoch,
        duration_hours=duration_hours,
        power=10.0,
        depth=0.01,
        snr=10.0,
        n_transits_observed=8,
        n_points_in_transit=80,
        v_shape_metric=None,
    )


def make_match(
    candidate,
    outcome="matched",
    pdisp="CANDIDATE",
    epoch_match=True,
    period_match=True,
    duration_match=True,
    score_complete=True,
):
    ev = MatchEvidence(
        kepid=int(candidate.target_id),
        kepoi_name="K00001.01",
        koi_disposition="CANDIDATE" if pdisp == "CANDIDATE" else "FALSE POSITIVE",
        koi_pdisposition=pdisp,
        candidate_period_days=candidate.period_days,
        koi_period_days=candidate.period_days,
        period_relation="P",
        period_abs_frac_diff=0.0,
        period_match=period_match,
        candidate_epoch_bkjd=candidate.epoch_bkjd,
        koi_time0bk=candidate.epoch_bkjd,
        epoch_offset_days=0.0,
        epoch_phase_offset_days=0.0,
        epoch_match=epoch_match,
        epoch_comparison_performed=True,
        epoch_gate_reason=None,
        candidate_duration_hours=candidate.duration_hours,
        koi_duration_hours=candidate.duration_hours,
        duration_abs_frac_diff=0.0,
        duration_match=duration_match,
        score=1.0 if score_complete else 0.8,
        score_components={
            "period": 1.0,
            "epoch": 1.0 if epoch_match else 0.0,
            "duration": 1.0 if duration_match else 0.0,
        },
        score_complete=score_complete,
        score_available_components={"period": True, "epoch": True, "duration": True},
    )
    return CandidateMatchResult(
        candidate_id=candidate.candidate_id,
        target_id=candidate.target_id,
        outcome=outcome,
        best_match=ev if outcome != "unmatched" else ev,
        all_evidence=[ev],
        reasons=["period_match_with_consistent_evidence"] if outcome == "matched" else [outcome],
    )


def base_ds_cfg(**kw):
    d = dict(
        n_bins=256,
        representation="flux_only",
        allow_small_dataset=True,
        min_observations=10,
        min_observed_transits=1,
        min_in_transit_points=1,
        min_occupied_bins=8,
        max_empty_bin_fraction=0.99,
        min_in_transit_bins=1,
    )
    d.update(kw)
    return DatasetConfig(**d)


def test_phase_folding_and_transit_centering():
    prep = make_preprocessed()
    cand = make_candidate()
    cfg = base_ds_cfg(n_bins=128)
    res = extract_candidate(cand, prep, cfg)
    assert res.status == "ok"
    assert res.tensor.shape == (128, 1)
    # transit at phase 0 should be a dip (negative) in detrended flux
    center = res.tensor[64, 0]  # middle bin around phase 0
    edge = res.tensor[0, 0]
    assert center < edge


def test_tensor_shapes_for_each_bin_count():
    prep = make_preprocessed()
    cand = make_candidate()
    for n in [128, 256, 512]:
        res = extract_candidate(cand, prep, base_ds_cfg(n_bins=n, representation="flux_only"))
        assert res.tensor.shape == (n, 1)
        res2 = extract_candidate(
            cand, prep, base_ds_cfg(n_bins=n, representation="flux_plus_coverage")
        )
        assert res2.tensor.shape == (n, 2)


def test_missing_bin_and_coverage_mask_behavior():
    # create sparse data with a gap
    t = np.linspace(0, 100, 500)
    flux = np.zeros_like(t)
    phase = ((t - 100.0 + 0.5 * 10.0) % 10.0) - 0.5 * 10.0
    flux[np.abs(phase) < 0.0625] -= 0.01
    # remove some observations to create empty bins
    keep = np.ones(len(t), dtype=bool)
    keep[200:260] = False
    t, flux = t[keep], flux[keep]
    prep = make_preprocessed(n=len(t))
    prep.combined_time_bkjd = t
    prep.combined_flux = flux
    prep.combined_flux_err = np.full(len(t), 0.001)
    prep.combined_segment_id = np.zeros(len(t), dtype=np.int32)
    prep.combined_quarter = np.zeros(len(t), dtype=np.int32)
    prep.time_bkjd = t
    prep.raw_flux = flux
    prep.raw_flux_err = np.full(len(t), 0.001)
    prep.quality = np.zeros(len(t), dtype=np.int32)
    prep.quarter = np.zeros(len(t), dtype=np.int32)
    prep.segment_id = np.zeros(len(t), dtype=np.int32)
    prep.is_valid = np.ones(len(t), dtype=bool)
    prep.exclusion_reason = np.array([""] * len(t), dtype=object)
    prep.normalized_flux = flux
    prep.detrended_flux = flux

    cand = make_candidate()
    res = extract_candidate(
        cand, prep, base_ds_cfg(n_bins=128, representation="flux_plus_coverage")
    )
    assert res.status in {"ok", "excluded"}
    if res.coverage_mask is not None:
        # coverage mask is 0 or 1
        assert set(np.unique(res.coverage_mask)).issubset({0.0, 1.0})
        # tensor channel 2 should reflect coverage
        if res.tensor is not None:
            assert np.allclose(res.tensor[:, 1] >= 0, True)


def test_no_catalogue_ephemerides_for_extraction():
    import inspect

    import astrotransit.dataset.extraction as ex
    import astrotransit.dataset.folding as fold
    src = inspect.getsource(ex).lower() + inspect.getsource(fold).lower()
    for token in ["koi_period", "koi_time0bk", "koi_duration", "koi_catalogue"]:
        assert token not in src


def test_d001_label_eligibility_and_d011_matching():
    prep = make_preprocessed(kepid=1)
    cand = make_candidate(kepid=1, cid="c1")
    match = make_match(cand, outcome="matched", pdisp="CANDIDATE")
    report = build_dataset(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        dataset_config=base_ds_cfg(),
        out_dir=Path(pytest.importorskip("tempfile").mkdtemp()),
    )
    assert report.counts["n_label_eligible"] >= 1


def test_exclusion_of_ambiguous_and_unmatched():
    prep = make_preprocessed(kepid=2)
    cand = make_candidate(kepid=2, cid="c2")
    match_amb = make_match(cand, outcome="ambiguous", pdisp="CANDIDATE")
    match_unm = make_match(cand, outcome="unmatched", pdisp="CANDIDATE")
    out = Path(pytest.importorskip("tempfile").mkdtemp())
    r1 = build_dataset(
        [{"candidate": cand, "preprocessed": prep, "match_result": match_amb}],
        dataset_config=base_ds_cfg(),
        out_dir=out / "a",
    )
    r2 = build_dataset(
        [{"candidate": cand, "preprocessed": prep, "match_result": match_unm}],
        dataset_config=base_ds_cfg(),
        out_dir=out / "b",
    )
    assert (
        r1.counts["n_supervised_train"]
        + r1.counts["n_supervised_val"]
        + r1.counts["n_supervised_test"]
        == 0
    )
    assert (
        r2.counts["n_supervised_train"]
        + r2.counts["n_supervised_val"]
        + r2.counts["n_supervised_test"]
        == 0
    )


def test_mixed_label_kepid_exclusion_ds003(tmp_path):
    prep = make_preprocessed(kepid=10)
    c1 = make_candidate(kepid=10, cid="c1")
    c2 = make_candidate(kepid=10, cid="c2", period=11.0)
    m1 = make_match(c1, pdisp="CANDIDATE")
    m2 = make_match(c2, pdisp="FALSE POSITIVE")
    report = build_dataset([
        {"candidate": c1, "preprocessed": prep, "match_result": m1},
        {"candidate": c2, "preprocessed": prep, "match_result": m2},
    ], dataset_config=base_ds_cfg(), out_dir=tmp_path)
    assert report.counts["n_mixed_label_kepids"] == 1
    assert (
        report.counts["n_supervised_train"]
        + report.counts["n_supervised_val"]
        + report.counts["n_supervised_test"]
        == 0
    )


def test_kepid_disjoint_splits(tmp_path):
    items = []
    for i, lab in enumerate(["CANDIDATE", "FALSE POSITIVE", "CANDIDATE", "FALSE POSITIVE"]):
        kepid = 100 + i
        prep = make_preprocessed(kepid=kepid)
        cand = make_candidate(kepid=kepid, cid=f"c{i}")
        match = make_match(cand, pdisp=lab)
        items.append({"candidate": cand, "preprocessed": prep, "match_result": match})
    build_dataset(items, dataset_config=base_ds_cfg(), out_dir=tmp_path)
    meta = pd.read_csv(tmp_path / "supervised_samples_metadata.csv")
    if not meta.empty:
        split_kepids = {
            s: set(meta[meta["split"] == s]["kepid"].astype(int))
            for s in ["train", "val", "test"]
        }
        assert split_kepids["train"].isdisjoint(split_kepids["val"])
        assert split_kepids["train"].isdisjoint(split_kepids["test"])
        assert split_kepids["val"].isdisjoint(split_kepids["test"])


def test_reproducible_splitting(tmp_path):
    items = []
    labels = [
        "CANDIDATE",
        "FALSE POSITIVE",
        "CANDIDATE",
        "FALSE POSITIVE",
        "CANDIDATE",
        "FALSE POSITIVE",
    ]
    for i, lab in enumerate(labels):
        kepid = 200 + i
        prep = make_preprocessed(kepid=kepid)
        cand = make_candidate(kepid=kepid, cid=f"c{i}")
        items.append(
            {"candidate": cand, "preprocessed": prep, "match_result": make_match(cand, pdisp=lab)}
        )
    cfg = base_ds_cfg(split_seed=123)
    build_dataset(items, dataset_config=cfg, out_dir=tmp_path/"r1")
    build_dataset(items, dataset_config=cfg, out_dir=tmp_path/"r2")
    m1 = pd.read_csv(tmp_path/"r1"/"supervised_samples_metadata.csv")
    m2 = pd.read_csv(tmp_path/"r2"/"supervised_samples_metadata.csv")
    if not m1.empty:
        a1 = m1.sort_values("sample_id")[["sample_id","split"]].to_dict("records")
        a2 = m2.sort_values("sample_id")[["sample_id","split"]].to_dict("records")
        assert a1 == a2


def test_nan_inf_rejection():
    prep = make_preprocessed()
    prep.combined_flux[:] = np.nan
    cand = make_candidate()
    res = extract_candidate(cand, prep, base_ds_cfg(min_observations=1))
    assert res.status != "ok"


def test_empty_and_insufficient_dataset_handling(tmp_path):
    report = build_dataset([], dataset_config=base_ds_cfg(), out_dir=tmp_path)
    assert report.counts["n_input_items"] == 0
    assert (tmp_path / "audit_report.json").exists()


def test_no_forbidden_features_in_tensor_metadata_contract(tmp_path):
    prep = make_preprocessed(kepid=5)
    cand = make_candidate(kepid=5)
    match = make_match(cand, pdisp="CANDIDATE")
    build_dataset(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        dataset_config=base_ds_cfg(),
        out_dir=tmp_path,
    )
    audit = json.loads((tmp_path / "audit_report.json").read_text())["audits"]["forbidden_features"]
    assert audit["ok"] is True
    # metadata may contain provenance-only forbidden fields, but tensors are only X arrays
    train_npz = list((tmp_path / "shards").glob("train_*.npz"))
    if train_npz:
        with np.load(train_npz[0], allow_pickle=True) as z:
            assert "X" in z and "y" in z and "sample_ids" in z
            # X has only flux/coverage channels
            assert z["X"].shape[2] in (1,2)

def test_checksum_manifest_covers_finalized_artifacts(tmp_path):
    prep = make_preprocessed(kepid=7)
    cand = make_candidate(kepid=7, cid="c7")
    match = make_match(cand, pdisp="CANDIDATE")
    build_dataset(
        [{"candidate": cand, "preprocessed": prep, "match_result": match}],
        dataset_config=base_ds_cfg(),
        out_dir=tmp_path,
    )
    checksums = (tmp_path / "checksums.sha256").read_text(encoding="utf-8")
    listed = {line.split("  ", 1)[1].strip() for line in checksums.splitlines() if line.strip()}
    expected = {
        "audit_report.json",
        "audit_report.md",
        "extraction_failures.jsonl",
        "label_map.json",
        "samples_metadata.csv",
        "split_manifest.json",
        "supervised_samples_metadata.csv",
    }
    assert expected.issubset(listed)
    assert "checksums.sha256" not in listed
    # every listed file exists and matches hash
    for line in checksums.splitlines():
        h, name = line.split("  ", 1)
        p = tmp_path / name.strip()
        assert p.exists()
        import hashlib

        got = hashlib.sha256(p.read_bytes()).hexdigest()
        assert got == h
