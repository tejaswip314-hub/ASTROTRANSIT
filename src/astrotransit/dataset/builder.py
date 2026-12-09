"""Dataset builder orchestration (DS-001..DS-006, D-001, D-011)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from astrotransit.data.label_mapping import load_label_mapping_policy
from astrotransit.dataset.audit import (
    audit_arrays,
    audit_label_provenance,
    audit_no_forbidden_features,
    audit_split_disjointness,
)
from astrotransit.dataset.config import load_dataset_config
from astrotransit.dataset.eligibility import D014_EXCLUDED_2P_REASON, evaluate_label_eligibility
from astrotransit.dataset.extraction import extract_candidate
from astrotransit.dataset.models import DatasetBuildReport, DatasetConfig, ExtractionResult
from astrotransit.dataset.splitting import split_samples
from astrotransit.dataset.storage import (
    CHECKSUM_EXCLUDED_DIRNAMES,
    CHECKSUM_EXCLUDED_FILENAMES,
    CHECKSUM_EXCLUSION_RATIONALE,
    select_checksum_files,
    write_checksums,
    write_json,
    write_jsonl,
    write_metadata_csv,
    write_npz_shards,
)
from astrotransit.matching.models import CandidateMatchResult
from astrotransit.preprocessing.models import PreprocessingResult
from astrotransit.search.models import BLSCandidate


def _hash_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


class OfficialPilotIdentityError(ValueError):
    """Raised when official pilot identity enforcement fails."""


def _is_official_pilot_output_dir(out_dir: Path) -> bool:
    try:
        from astrotransit.paths import project_root

        rel = out_dir.resolve().relative_to(project_root().resolve()).as_posix().lower()
    except Exception:
        rel = out_dir.resolve().as_posix().lower()
    return "data/processed/pilot" in rel or rel.endswith("/pilot") or "/pilot/" in rel


def _collect_identity_reports(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    seen: set[str] = set()
    anon = 0

    def _invalid_report(source_path: Any = "") -> dict[str, Any]:
        return {
            "source_path": "" if source_path is None else str(source_path),
            "source_sha256": None,
            "observed_kepid": None,
            "expected_kepid": None,
            "validated": False,
            "status": "not_validated",
            "mode": "inspection_only",
        }

    def _add_report(rep: dict[str, Any], *, dedupe_by_path: bool) -> None:
        nonlocal anon
        key = str(rep.get("source_path", ""))
        if dedupe_by_path and key:
            if key in seen:
                return
            seen.add(key)
        else:
            # Missing/empty/malformed path or explicitly non-deduped report: preserve distinctly.
            anon += 1
            key = f"__anon_invalid__:{anon}:{key}"
            seen.add(key)
        reports.append(rep)

    for item in items:
        prep = item.get("preprocessed")
        if prep is None:
            continue
        summary = getattr(prep, "summary", None)
        src_reports = summary.get("source_identity_reports") if isinstance(summary, dict) else None
        if isinstance(src_reports, list):
            # Combined preprocessing: expand per-source reports. Do not infer/massage evidence.
            if len(src_reports) == 0:
                _add_report(_invalid_report(getattr(prep, "source_path", "")), dedupe_by_path=False)
                continue
            for sr in src_reports:
                if not isinstance(sr, dict):
                    _add_report(_invalid_report(""), dedupe_by_path=False)
                    continue
                rep = {
                    "source_path": (
                        "" if sr.get("source_path") is None else str(sr.get("source_path", ""))
                    ),
                    "source_sha256": sr.get("source_sha256"),
                    "observed_kepid": sr.get("observed_kepid"),
                    "expected_kepid": sr.get("expected_kepid"),
                    "validated": sr.get("validated", False),
                    "status": sr.get("status", "not_validated"),
                    "mode": sr.get("mode", "inspection_only"),
                }
                # Valid-looking reports with a real source path dedupe by original path.
                # Missing/empty/malformed paths are preserved as distinct evidence.
                has_path = bool(str(rep.get("source_path", "")).strip())
                _add_report(rep, dedupe_by_path=has_path)
            continue

        ident = {}
        if isinstance(summary, dict):
            ident = summary.get("target_identity_validation") or {}
        rep = {
            "source_path": str(getattr(prep, "source_path", "")),
            "source_sha256": getattr(prep, "source_sha256", None),
            "observed_kepid": getattr(prep, "kepid", None),
            "expected_kepid": ident.get("expected_kepid"),
            "validated": bool(ident.get("validated", False)),
            "status": ident.get("status", "not_validated"),
            "mode": ident.get("mode", "inspection_only"),
        }
        has_path = bool(str(rep.get("source_path", "")).strip())
        _add_report(rep, dedupe_by_path=has_path)
    return reports


def _enforce_official_pilot_identity(
    items: list[dict[str, Any]], identity_reports: list[dict[str, Any]]
) -> None:
    if not items:
        raise OfficialPilotIdentityError(
            "Official pilot dataset build requires at least one validated input item."
        )
    if not identity_reports:
        raise OfficialPilotIdentityError(
            "Official pilot dataset build requires target identity validation reports for every "
            "input FITS/source file."
        )
    bad: list[dict[str, Any]] = []
    for rep in identity_reports:
        expected = rep.get("expected_kepid")
        observed = rep.get("observed_kepid")
        ok = (
            rep.get("validated") is True
            and rep.get("status") == "match"
            and expected is not None
            and observed is not None
            and int(expected) == int(observed)
        )
        if not ok:
            bad.append(rep)
    if bad:
        raise OfficialPilotIdentityError(
            "Official pilot dataset build blocked: every FITS/source must have explicit "
            "expected KEPID and verified matching observed KEPID before preprocessing/BLS/"
            "matching/dataset extraction. Invalid or missing identity reports: "
            + json.dumps(bad, sort_keys=True)
        )


def build_dataset(
    items: list[dict[str, Any]],
    *,
    dataset_config: DatasetConfig | str | Path = "dataset",
    out_dir: str | Path,
    dataset_id: str | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    search_config: dict[str, Any] | None = None,
    matching_config: dict[str, Any] | None = None,
    koi_catalogue_sha256: str | None = None,
    label_policy: dict[str, Any] | None = None,
    official_pilot: bool = False,
    processing_mode: str | None = None,
    input_identity_reports: list[dict[str, Any]] | None = None,
    processing_manifest: dict[str, Any] | None = None,
) -> DatasetBuildReport:
    """Build dataset from candidate/preprocessed/matching items.

    Each item must contain:
      - candidate: BLSCandidate
      - preprocessed: PreprocessingResult
      - match_result: CandidateMatchResult | None
    """
    cfg = (
        dataset_config
        if isinstance(dataset_config, DatasetConfig)
        else load_dataset_config(dataset_config)
    )
    out = Path(out_dir)
    mode = processing_mode or ("official_pilot" if official_pilot else "generic")
    if mode not in {"generic", "official_pilot"}:
        raise ValueError(f"Unsupported processing_mode: {mode}")
    if mode != "official_pilot" and _is_official_pilot_output_dir(out):
        raise OfficialPilotIdentityError(
            "Refusing to write to an official pilot output directory in non-official mode. "
            "Use official_pilot processing with validated target identity for every FITS."
        )

    derived_identity_reports = _collect_identity_reports(items)
    identity_reports = (
        input_identity_reports if input_identity_reports is not None else derived_identity_reports
    )
    if mode == "official_pilot":
        _enforce_official_pilot_identity(items, identity_reports)
        # Ensure derived reports also all valid (covers direct bypass with fake reports).
        _enforce_official_pilot_identity(items, derived_identity_reports)

    out.mkdir(parents=True, exist_ok=True)
    policy = label_policy or load_label_mapping_policy("label_mapping")

    ts = datetime.now(UTC).strftime("%Y%m%d")
    ds_id = dataset_id or f"astrotransit-cnn-ds-{ts}-{_hash_obj(asdict(cfg))[:8]}"

    extraction_results: list[ExtractionResult] = []
    eligibilities = []
    records: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []

    for item in items:
        cand: BLSCandidate = item["candidate"]
        prep: PreprocessingResult = item["preprocessed"]
        match: CandidateMatchResult | None = item.get("match_result")

        elig = evaluate_label_eligibility(cand.candidate_id, prep.kepid, match, cfg, policy)
        eligibilities.append(elig)

        best_match = match.best_match if match is not None else None
        extra_meta = {
            "label": elig.label,
            "label_class": elig.label_class,
            "label_source": elig.label_source,
            "label_eligible": elig.eligible,
            "label_reason": elig.reason,
            "matched_kepoi_name": elig.matched_kepoi_name,
            "koi_pdisposition": elig.koi_pdisposition,
            "koi_disposition": elig.koi_disposition,
            "d011_outcome": match.outcome if match else None,
            "d011_period_relation": best_match.period_relation if best_match is not None else None,
            "dataset_id": ds_id,
        }
        ext = extract_candidate(cand, prep, cfg, extra_metadata=extra_meta)
        extraction_results.append(ext)

        rec = ext.to_metadata_record()
        # if extraction excluded/failed, label_eligible becomes false for supervised set
        if ext.status != "ok":
            rec["label_eligible"] = False
            rec["label"] = None
            rec["label_class"] = None
            rec["label_reason"] = rec.get("label_reason") or ext.exclusion_reason
        records.append(rec)
        if rec.get("label_eligible") is not True or ext.status != "ok":
            exclusion_rows.append(
                {
                    "sample_id": rec.get("sample_id"),
                    "candidate_id": rec.get("candidate_id"),
                    "kepid": rec.get("kepid"),
                    "extraction_status": ext.status,
                    "exclusion_reason": ext.exclusion_reason,
                    "label_eligible": rec.get("label_eligible"),
                    "label_reason": rec.get("label_reason"),
                }
            )

    # RC-1: fail closed on duplicate sample IDs
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for r in records:
        sid = r.get("sample_id")
        if sid in seen_ids:
            dup_ids.append(str(sid))
        else:
            seen_ids.add(sid)
    if dup_ids:
        raise ValueError(f"Duplicate sample_id detected (RC-1 integrity violation): {sorted(set(dup_ids))[:10]}")  # noqa: E501

    split_result = split_samples(records, cfg)
    for r in records:
        sid = r["sample_id"]
        r["split"] = split_result.assignments.get(sid, "excluded")
        kepid = int(r["kepid"]) if r.get("kepid") is not None else None
        target_reason = split_result.report.get("excluded_targets", {}).get(str(kepid))
        # RC-2: preserve scientific eligibility; split controls supervised inclusion only.
        r["scientific_label_eligible"] = bool(r.get("label_eligible")) and r.get("label") in (0, 1)
        r["scientific_label"] = r.get("label")
        r["scientific_label_class"] = r.get("label_class")
        r["scientific_label_reason"] = r.get("label_reason")
        r["split_exclusion_reason"] = None
        r["included_in_supervised_arrays"] = False
        if r["split"] in {"train", "val", "test"}:
            if r.get("scientific_label_eligible") and r.get("extraction_status") == "ok":
                r["included_in_supervised_arrays"] = True
            else:
                r["split"] = "excluded"
                r["split_exclusion_reason"] = r.get("exclusion_reason") or "not_supervised_eligible"
        if r["split"] == "excluded":
            # D-014 precedence (narrow): a per-record D-014 exclusion remains
            # the primary split_exclusion_reason even when its KEPID was
            # excluded at split stage. All other records keep target_reason
            # precedence; no broad precedence reorder.
            d014_reason = (
                D014_EXCLUDED_2P_REASON
                if r.get("label_reason") == D014_EXCLUDED_2P_REASON
                else None
            )
            r["split_exclusion_reason"] = (
                r.get("split_exclusion_reason")
                or r.get("exclusion_reason")
                or d014_reason
                or target_reason
                or ("not_supervised_eligible" if r.get("scientific_label_eligible") else r.get("label_reason"))  # noqa: E501
            )
            # Legacy label_eligible remains scientific; inclusion is separate.
            # For backward compatibility, expose included_in_supervised_arrays clearly.
            if r.get("scientific_label_eligible"):
                exclusion_rows.append(
                    {
                        "sample_id": r.get("sample_id"),
                        "candidate_id": r.get("candidate_id"),
                        "kepid": r.get("kepid"),
                        "extraction_status": r.get("extraction_status"),
                        "exclusion_reason": r.get("exclusion_reason"),
                        "scientific_label_eligible": r.get("scientific_label_eligible"),
                        "scientific_label_reason": r.get("scientific_label_reason"),
                        "split": r.get("split"),
                        "split_exclusion_reason": r.get("split_exclusion_reason"),
                    }
                )

    mixed_kepids = {
        int(k)
        for k, v in split_result.report.get("excluded_targets", {}).items()
        if v == "mixed_label_kepid"
    }

    # Build supervised arrays per split
    shard_entries = []
    split_arrays: dict[str, dict[str, Any]] = {}
    for split in ["train", "val", "test"]:
        split_recs = [r for r in records if r.get("included_in_supervised_arrays") and r.get("split") == split]  # noqa: E501
        X_list, y_list, ids, masks = [], [], [], []
        for r in split_recs:
            ext = next((e for e in extraction_results if e.sample_id == r["sample_id"]), None)
            if ext is None or ext.tensor is None or ext.status != "ok":
                continue
            X_list.append(ext.tensor)
            y_list.append(int(r["label"]))
            ids.append(r["sample_id"])
            cov_mask = (
                ext.coverage_mask
                if ext.coverage_mask is not None
                else np.ones(cfg.n_bins, dtype=np.float32)
            )
            masks.append(cov_mask)
        if X_list:
            X = np.stack(X_list).astype(np.float32)
            y = np.array(y_list, dtype=np.int64)
            cov = np.stack(masks).astype(np.float32)
        else:
            n_channels = 2 if cfg.representation == "flux_plus_coverage" else 1
            X = np.zeros((0, cfg.n_bins, n_channels), dtype=np.float32)
            y = np.zeros((0,), dtype=np.int64)
            cov = np.zeros((0, cfg.n_bins), dtype=np.float32)
        split_arrays[split] = {"X": X, "y": y, "ids": ids, "coverage_masks": cov}
        shard_entries.extend(
            write_npz_shards(out / "shards", split, X, y, ids, cov, cfg.shard_size)
        )

    # Audits
    audits = {}
    for split, arr in split_arrays.items():
        n_channels = 2 if cfg.representation == "flux_plus_coverage" else 1
        audits[f"arrays_{split}"] = audit_arrays(
            arr["X"],
            arr["y"],
            arr["ids"],
            arr["coverage_masks"],
            cfg.n_bins,
            n_channels,
        )
    split_records = {
        s: [r for r in records if r.get("included_in_supervised_arrays") and r.get("split") == s]
        for s in ["train", "val", "test"]
    }
    audits["split_disjointness"] = audit_split_disjointness(split_records)
    audits["label_provenance"] = audit_label_provenance(records)
    audits["forbidden_features"] = audit_no_forbidden_features(records)

    # Save metadata
    write_metadata_csv(out / "samples_metadata.csv", records)
    supervised = [r for r in records if r.get("included_in_supervised_arrays") is True]
    write_metadata_csv(out / "supervised_samples_metadata.csv", supervised)
    failures = [r for r in records if r.get("extraction_status") != "ok"]
    write_jsonl(out / "extraction_failures.jsonl", failures)
    write_json(out / "split_manifest.json", split_result.report)
    write_json(out / "label_map.json", {
        "decision_id": "D-001",
        "source_field": "koi_pdisposition",
        "classes": {"0": "false_positive_like", "1": "candidate_like"},
    })

    d014_exclusion_reason = D014_EXCLUDED_2P_REASON
    n_d014_2p_excluded = sum(1 for r in records if r.get("label_reason") == d014_exclusion_reason)
    n_d014_2p_matched_preserved = sum(
        1
        for r in records
        if r.get("label_reason") == d014_exclusion_reason and r.get("d011_outcome") == "matched"
    )
    exclusion_reason_counts: dict[str, int] = {}
    for r in records:
        reason = r.get("label_reason")
        if r.get("included_in_supervised_arrays") is True or not reason:
            continue
        exclusion_reason_counts[str(reason)] = exclusion_reason_counts.get(str(reason), 0) + 1

    counts = {
        "n_input_items": len(items),
        "n_extraction_ok": sum(1 for r in records if r.get("extraction_status") == "ok"),
        "n_extraction_excluded": sum(
            1 for r in records if r.get("extraction_status") == "excluded"
        ),
        "n_extraction_failed": sum(1 for r in records if r.get("extraction_status") == "failed"),
        "n_scientific_label_eligible": sum(1 for r in records if r.get("scientific_label_eligible") is True),  # noqa: E501
        "n_included_in_supervised_arrays": sum(1 for r in records if r.get("included_in_supervised_arrays") is True),  # noqa: E501
        "n_label_eligible": sum(1 for r in records if r.get("included_in_supervised_arrays") is True),  # noqa: E501
        "n_supervised_train": len(split_arrays["train"]["ids"]),
        "n_supervised_val": len(split_arrays["val"]["ids"]),
        "n_supervised_test": len(split_arrays["test"]["ids"]),
        "n_mixed_label_kepids": len(mixed_kepids),
        "n_unique_kepids": len(
            {int(r["kepid"]) for r in records if r.get("kepid") is not None}
        ),
        "class_counts_supervised": {
            "positive": sum(
                1
                for r in records
                if r.get("included_in_supervised_arrays") and r.get("label") == 1
            ),
            "negative": sum(
                1
                for r in records
                if r.get("included_in_supervised_arrays") and r.get("label") == 0
            ),
        },
        "n_d014_2p_alias_excluded_supervised": n_d014_2p_excluded,
        "n_d014_2p_alias_matched_preserved_in_records": n_d014_2p_matched_preserved,
        "n_supervised_eligible_after_d014": sum(
            1 for r in records if r.get("included_in_supervised_arrays") is True
        ),
        "exclusion_reason_counts": exclusion_reason_counts,
    }

    limitations = [
        (
            "Dataset parameters (N, thresholds, window, split fractions) are UNVALIDATED "
            "unless explicitly supported by experiments."
        ),
        "KOI labels are catalogue dispositions (D-001), not independently confirmed planets.",
        (
            "D-011 numerical tolerances/score weights are unvalidated; matching is "
            "post-discovery only."
        ),
        "Phase folding may smear BLS period/epoch errors and TTV/odd-even variability.",
        "Small independent target counts can make CNN training/evaluation unreliable.",
    ]
    warnings = []
    if split_result.report.get("status") != "ok":
        warnings.append(f"split_status:{split_result.report.get('status')}")
    if counts["n_supervised_train"] == 0:
        warnings.append("no_supervised_training_samples")

    report = DatasetBuildReport(
        dataset_id=ds_id,
        config={
            "dataset": asdict(cfg),
            "preprocessing": preprocessing_config,
            "search": search_config,
            "matching": matching_config,
            "koi_catalogue_sha256": koi_catalogue_sha256,
        },
        counts=counts,
        splits=split_result.report,
        provenance={
            "created_utc": _utc_now(),
            "dataset_id": ds_id,
            "builder": "astrotransit.dataset.builder.build_dataset",
            "config_hash": _hash_obj(asdict(cfg)),
            "label_policy_decision": policy.get("decision_id"),
            "supervised_eligibility_policy_d014": {
                "policy_id": "D-014",
                "description": (
                    "Exclude D-011-matched 2P alias candidates from ordinary supervised training "
                    "arrays only; preserve discovery/match/label/provenance records."
                ),
                "exclusion_reason": d014_exclusion_reason,
                "authoritative_alias_field": "MatchEvidence.period_relation",
                "authoritative_alias_value": "2P",
            },
            "processing_mode": mode,
            "official_pilot": mode == "official_pilot",
            "target_identity_validation_enforced": mode == "official_pilot",
        },
        exclusions=exclusion_rows[:5000],
        limitations=limitations,
        warnings=warnings,
    )
    report.checksums = {
        "checksums_sha256_file": "checksums.sha256",
        "checksums_manifest_excludes_self": True,
        "excluded_transient_artifacts": sorted(
            name for name in CHECKSUM_EXCLUDED_FILENAMES if name != "checksums.sha256"
        ),
        "excluded_transient_directories": sorted(CHECKSUM_EXCLUDED_DIRNAMES),
        "exclusion_rationale": CHECKSUM_EXCLUSION_RATIONALE,
    }
    report_dict = report.to_dict()
    report_dict["audits"] = audits
    report_dict["shards"] = shard_entries
    report_dict["input_identity_reports"] = identity_reports
    report_dict["target_identity_validation"] = {
        "processing_mode": mode,
        "official_pilot": mode == "official_pilot",
        "all_inputs_validated": all(
            r.get("validated") is True and r.get("status") == "match" for r in identity_reports
        ),
        "n_inputs": len(identity_reports),
        "n_validated_match": sum(
            1 for r in identity_reports if r.get("validated") is True and r.get("status") == "match"
        ),
    }

    processing_manifest_path = None
    if processing_manifest is not None:
        processing_manifest_path = out / "processing_manifest.json"
        write_json(processing_manifest_path, processing_manifest)
        report_dict["processing_manifest"] = {
            "path": "processing_manifest.json",
            "included_in_checksums": True,
        }

    # Finalize audit_report.json before checksum manifest so manifest covers it.
    write_json(out / "audit_report.json", report_dict)

    md_lines = [
        f"# Dataset Build Report - {ds_id}",
        "",
        f"- Created: {report.provenance['created_utc']}",
        f"- Processing mode: {mode}",
        f"- Official pilot: {mode == 'official_pilot'}",
        f"- Split status: {split_result.report.get('status')}",
        (
            "- Supervised train/val/test: "
            f"{counts['n_supervised_train']}/{counts['n_supervised_val']}/"
            f"{counts['n_supervised_test']}"
        ),
        f"- Unique KEPIDs: {counts['n_unique_kepids']}",
        f"- Mixed-label KEPIDs excluded (DS-003): {counts['n_mixed_label_kepids']}",
        (
            "- D-014 2P alias candidates excluded from supervised arrays: "
            f"{counts['n_d014_2p_alias_excluded_supervised']}"
        ),
        (
            "- D-014 2P matched candidates preserved in records: "
            f"{counts['n_d014_2p_alias_matched_preserved_in_records']}"
        ),
        f"- Supervised-eligible after D-014: {counts['n_supervised_eligible_after_d014']}",
        "",
        "## D-014 Supervised Eligibility Policy",
        "",
        "- Policy: D-014 (conservative 2P alias supervised exclusion).",
        (
            "- Scope: supervised training-array eligibility only; "
            "discovery/matching/labels/provenance unchanged."
        ),
        (
            "- Authoritative alias field: `MatchEvidence.period_relation == \"2P\"` "
            "(existing D-011 classification)."
        ),
        f"- Exclusion reason: `{d014_exclusion_reason}`.",
        "",
        "## Target Identity Validation",
        "",
        "| Source | Expected KEPID | Observed KEPID | Validated | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for r in identity_reports:
        md_lines.append(
            f"| {r.get('source_path','')} | {r.get('expected_kepid')} | "
            f"{r.get('observed_kepid')} | {r.get('validated')} | {r.get('status')} |"
        )
    md_lines += ["", "## Warnings"]
    for w in warnings:
        md_lines.append(f"- {w}")
    md_lines += ["", "## Limitations"]
    for limitation in limitations:
        md_lines.append(f"- {limitation}")
    md_lines += ["", "## Audits"]
    for k, v in audits.items():
        md_lines.append(f"- {k}: ok={v.get('ok')} issues={len(v.get('issues', []))}")
    checksum_coverage = "audit_report.json and audit_report.md"
    if processing_manifest_path is not None:
        checksum_coverage += " and processing_manifest.json"
    excluded_files = ", ".join(
        f"`{name}`"
        for name in sorted(CHECKSUM_EXCLUDED_FILENAMES)
        if name != "checksums.sha256"
    )
    excluded_dirs = ", ".join(f"`{name}/`" for name in sorted(CHECKSUM_EXCLUDED_DIRNAMES))
    md_lines += [
        "",
        "## Checksums",
        (
            "- checksums.sha256 covers finalized scientific artifacts and persistent "
            f"provenance, including {checksum_coverage}."
        ),
        (
            "- checksums.sha256 excludes itself and these documented transient/mutable "
            f"workflow artifacts: {excluded_files}"
            + (f"; directories: {excluded_dirs}" if excluded_dirs else "")
            + "."
        ),
        f"- Rationale: {CHECKSUM_EXCLUSION_RATIONALE}",
    ]
    (out / "audit_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # checksums manifest covers finalized scientific artifacts and persistent
    # provenance, excluding the documented transient/mutable workflow artifacts.
    generated = select_checksum_files(out)
    write_checksums(out, generated)

    return report
