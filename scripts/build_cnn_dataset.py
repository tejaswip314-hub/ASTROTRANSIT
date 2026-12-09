"""CLI for reproducible CNN dataset construction.

Does not train CNN. Builds tensors, manifests, audits, and checksums.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astrotransit.dataset import build_dataset, load_dataset_config
from astrotransit.matching import load_matching_config, match_bls_candidates
from astrotransit.paths import project_root
from astrotransit.preprocessing.pipeline import preprocess_lightcurve_file
from astrotransit.search.bls import search_bls_from_preprocessing


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-config", default="dataset", help="Dataset config name or path")
    p.add_argument("--fits", nargs="+", required=True, help="Kepler FITS file(s)")
    p.add_argument("--koi-catalogue", required=True, help="KOI catalogue CSV path")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--dataset-id", default=None)
    p.add_argument("--n-bins", type=int, choices=[128, 256, 512], default=None)
    p.add_argument("--representation", choices=["flux_only", "flux_plus_coverage"], default=None)
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--allow-small-dataset", action="store_true")
    p.add_argument("--search-config", default="search")
    p.add_argument("--matching-config", default="matching")
    p.add_argument("--preprocessing-config", default="preprocessing")
    p.add_argument(
        "--expected-kepid",
        type=int,
        nargs="+",
        default=None,
        help="Trusted expected KEPID(s), one per --fits in order. Required for --official-pilot.",
    )
    p.add_argument(
        "--official-pilot",
        action="store_true",
        help=(
            "Enforce official pilot identity policy: explicit expected KEPID required "
            "for every FITS."
        ),
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from astrotransit.dataset.config import validate_dataset_config
    from astrotransit.dataset.models import DatasetConfig

    ds_cfg = load_dataset_config(args.dataset_config)
    updates = ds_cfg.__dict__.copy()
    if args.n_bins is not None:
        updates["n_bins"] = args.n_bins
    if args.representation is not None:
        updates["representation"] = args.representation
    if args.split_seed is not None:
        updates["split_seed"] = args.split_seed
    if args.allow_small_dataset:
        updates["allow_small_dataset"] = True
    ds_cfg = DatasetConfig(**updates)
    validate_dataset_config(ds_cfg)

    project_root()
    koi_path = Path(args.koi_catalogue)
    if not koi_path.exists():
        raise FileNotFoundError(f"KOI catalogue not found: {koi_path}")

    # Load configs
    from astrotransit.preprocessing.pipeline import load_preprocessing_config
    from astrotransit.search.config import load_search_config

    search_cfg = load_search_config(args.search_config)
    match_cfg = load_matching_config(args.matching_config)
    prep_cfg = load_preprocessing_config(args.preprocessing_config)

    fits_paths = [Path(f) for f in args.fits]
    expected = args.expected_kepid
    if expected is not None and len(expected) == 1 and len(fits_paths) > 1:
        raise SystemExit("--expected-kepid count must match --fits count")
    if expected is not None and len(expected) != len(fits_paths):
        raise SystemExit(
            f"--expected-kepid count ({len(expected)}) must match --fits count ({len(fits_paths)})"
        )
    if args.official_pilot and expected is None:
        raise SystemExit(
            "Official pilot dataset build requires --expected-kepid for every FITS file."
        )
    expected_kepids = list(expected) if expected is not None else [None] * len(fits_paths)

    items = []
    identity_reports = []
    for fits_path, expected_kepid in zip(fits_paths, expected_kepids, strict=False):
        if not fits_path.exists():
            raise FileNotFoundError(f"FITS file not found: {fits_path}")
        prep = preprocess_lightcurve_file(fits_path, prep_cfg, expected_kepid=expected_kepid)
        ident = (prep.summary or {}).get("target_identity_validation", {})
        identity_reports.append(
            {
                "source_path": str(fits_path),
                "source_sha256": prep.source_sha256,
                "expected_kepid": expected_kepid,
                "observed_kepid": prep.kepid,
                "validated": bool(ident.get("validated", expected_kepid is not None)),
                "status": ident.get(
                    "status", "match" if expected_kepid is not None else "not_validated"
                ),
            }
        )
        search_res = search_bls_from_preprocessing(prep, search_cfg)
        match_report = match_bls_candidates(search_res.candidates, koi_path, match_cfg)
        match_by_id = {r.candidate_id: r for r in match_report.results}
        for cand in search_res.candidates:
            items.append(
                {
                    "candidate": cand,
                    "preprocessed": prep,
                    "match_result": match_by_id.get(cand.candidate_id),
                }
            )

    report = build_dataset(
        items,
        dataset_config=ds_cfg,
        out_dir=args.out_dir,
        dataset_id=args.dataset_id,
        preprocessing_config=prep_cfg.__dict__,
        search_config=search_cfg.__dict__,
        matching_config=match_cfg.__dict__,
        official_pilot=bool(args.official_pilot),
        input_identity_reports=identity_reports,
    )

    summary = {
        "dataset_id": report.dataset_id,
        "out_dir": str(Path(args.out_dir)),
        "processing_mode": "official_pilot" if args.official_pilot else "generic",
        "official_pilot": bool(args.official_pilot),
        "counts": report.counts,
        "split_status": report.splits.get("status"),
        "warnings": report.warnings,
        "identity_reports": identity_reports,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())