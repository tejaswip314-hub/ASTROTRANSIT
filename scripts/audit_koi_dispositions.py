"""Reproducible exploratory audit of the KOI cumulative catalogue snapshot.

Reads the raw CSV without modification and writes audit artefacts to
reports/experiments/. Does not select or change a label policy (D-001 remains open).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_pdisposition",
    "koi_score",
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_time0bk",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
]

RELEVANT_MISSINGNESS_COLUMNS = [
    "kepoi_name",
    "kepid",
    "koi_disposition",
    "koi_pdisposition",
    "koi_time0bk",
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_score",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_snapshot(csv_path: Path) -> pd.DataFrame:
    """Load the raw snapshot exactly as CSV; do not normalize values."""
    return pd.read_csv(csv_path)


def verify_schema(df: pd.DataFrame, expected_columns: list[str]) -> dict[str, Any]:
    actual = list(df.columns)
    return {
        "expected_columns": expected_columns,
        "actual_columns": actual,
        "columns_match_expected": actual == expected_columns,
        "missing_expected_columns": [c for c in expected_columns if c not in actual],
        "unexpected_columns": [c for c in actual if c not in expected_columns],
    }


def missingness(df: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    n = len(df)
    rows = []
    for col in columns:
        if col not in df.columns:
            rows.append(
                {
                    "column": col,
                    "missing_count": None,
                    "missing_percent": None,
                    "present": False,
                }
            )
            continue
        missing = int(df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "missing_count": missing,
                "missing_percent": (missing / n * 100) if n else 0.0,
                "present": True,
            }
        )
    return rows


def distribution(df: pd.DataFrame, column: str) -> dict[str, int]:
    # Preserve source values as-is (including NaN represented separately)
    counts = df[column].value_counts(dropna=False)
    out: dict[str, int] = {}
    for k, v in counts.items():
        key = "<NA>" if pd.isna(k) else str(k)
        out[key] = int(v)
    return out


def disagreement_analysis(df: pd.DataFrame) -> dict[str, Any]:
    a = df["koi_disposition"]
    b = df["koi_pdisposition"]
    disagree_mask = a.fillna("<NA>").astype(str) != b.fillna("<NA>").astype(str)
    disagree_count = int(disagree_mask.sum())
    n = len(df)
    disagree_rows = df.loc[
        disagree_mask, ["kepoi_name", "kepid", "koi_disposition", "koi_pdisposition"]
    ].copy()
    # Keep a small deterministic sample for reporting: first 20 disagreements by original order
    sample = disagree_rows.head(20).to_dict(orient="records")
    return {
        "disagree_count": disagree_count,
        "disagree_percent": (disagree_count / n * 100) if n else 0.0,
        "sample": sample,
    }


def crosstab_dispositions(df: pd.DataFrame) -> pd.DataFrame:
    # Include NaN as a visible category
    a = df["koi_disposition"].fillna("<NA>").astype(str)
    b = df["koi_pdisposition"].fillna("<NA>").astype(str)
    ct = pd.crosstab(a, b, dropna=False)
    ct.index.name = "koi_disposition"
    ct.columns.name = "koi_pdisposition"
    return ct


def duplicate_analysis(df: pd.DataFrame) -> dict[str, Any]:
    dup_koi = (
        df[df.duplicated(subset=["kepoi_name"], keep=False)]
        if "kepoi_name" in df.columns
        else df.iloc[0:0]
    )
    dup_kepid = (
        df[df.duplicated(subset=["kepid"], keep=False)]
        if "kepid" in df.columns
        else df.iloc[0:0]
    )
    kepid_counts = df["kepid"].value_counts()
    multi_koi_targets = int((kepid_counts > 1).sum())
    max_kois_per_target = int(kepid_counts.max()) if not kepid_counts.empty else 0
    return {
        "duplicate_kepoi_name_rows": int(dup_koi.shape[0]),
        "duplicate_kepoi_name_values": int(df["kepoi_name"].duplicated().sum()),
        "duplicate_kepid_rows": int(dup_kepid.shape[0]),
        "unique_kepid_count": int(df["kepid"].nunique()),
        "targets_with_multiple_kois": multi_koi_targets,
        "max_kois_per_target": max_kois_per_target,
        "kois_per_target_distribution": {
            str(k): int(v) for k, v in kepid_counts.value_counts().sort_index().items()
        },
    }


def build_audit(
    df: pd.DataFrame, csv_path: Path, manifest_path: Path | None = None
) -> dict[str, Any]:
    manifest = None
    if manifest_path and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    schema = verify_schema(df, REQUIRED_COLUMNS)
    miss_all = missingness(df, list(df.columns))
    miss_relevant = missingness(df, RELEVANT_MISSINGNESS_COLUMNS)
    dist_disp = distribution(df, "koi_disposition")
    dist_pdisp = distribution(df, "koi_pdisposition")
    disagree = disagreement_analysis(df)
    dups = duplicate_analysis(df)

    audit: dict[str, Any] = {
        "snapshot": {
            "csv_path": str(csv_path).replace("\\", "/"),
            "sha256": sha256_file(csv_path),
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
        },
        "manifest": {
            "path": str(manifest_path).replace("\\", "/") if manifest_path else None,
            "row_count": manifest.get("snapshot", {}).get("row_count") if manifest else None,
            "sha256": manifest.get("snapshot", {}).get("sha256") if manifest else None,
            "matches_snapshot": (
                manifest.get("snapshot", {}).get("sha256") == sha256_file(csv_path)
                if manifest
                else None
            ),
        },
        "schema": schema,
        "unique_counts": {
            "unique_kepoi_name": int(df["kepoi_name"].nunique()),
            "unique_kepid": int(df["kepid"].nunique()),
        },
        "distributions": {
            "koi_disposition": dist_disp,
            "koi_pdisposition": dist_pdisp,
        },
        "missingness_all_columns": miss_all,
        "missingness_relevant_columns": miss_relevant,
        "disagreement": {
            "count": disagree["disagree_count"],
            "percent": disagree["disagree_percent"],
            "sample": disagree["sample"],
        },
        "duplicates": dups,
        "notes": [
            "Raw source values preserved; no label normalization or mapping applied.",
            "D-001 (label source field) remains open; this audit is evidence only.",
        ],
    }
    return audit


def write_reports(audit: dict[str, Any], df: pd.DataFrame, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "day2_koi_audit.json"
    md_path = out_dir / "day2_koi_audit.md"
    crosstab_path = out_dir / "day2_koi_crosstab.csv"
    disagreements_path = out_dir / "day2_koi_disagreements_sample.csv"

    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    ct = crosstab_dispositions(df)
    ct.to_csv(crosstab_path)

    disagree_mask = df["koi_disposition"].fillna("<NA>").astype(str) != df[
        "koi_pdisposition"
    ].fillna("<NA>").astype(str)
    disagree_rows = df.loc[
        disagree_mask,
        ["kepoi_name", "kepid", "koi_disposition", "koi_pdisposition", "koi_score"],
    ]
    disagree_rows.head(50).to_csv(disagreements_path, index=False)

    md = render_markdown(audit, ct)
    md_path.write_text(md, encoding="utf-8")

    return {
        "json": str(json_path).replace("\\", "/"),
        "markdown": str(md_path).replace("\\", "/"),
        "crosstab_csv": str(crosstab_path).replace("\\", "/"),
        "disagreements_csv": str(disagreements_path).replace("\\", "/"),
    }


def render_markdown(audit: dict[str, Any], crosstab: pd.DataFrame) -> str:
    snap = audit["snapshot"]
    uniq = audit["unique_counts"]
    dis = audit["disagreement"]
    dups = audit["duplicates"]
    lines: list[str] = []
    lines.append("# Day 2 KOI Disposition Audit")
    lines.append("")
    lines.append(
        "**Scope:** Exploratory audit of the existing downloaded KOI cumulative snapshot. "
    )
    lines.append("**No label policy selected. D-001 remains open.**")
    lines.append("")
    lines.append("## Snapshot")
    lines.append("")
    lines.append(f"- CSV: `{snap['csv_path']}`")
    lines.append(f"- SHA-256: `{snap['sha256']}`")
    lines.append(f"- Rows: {snap['row_count']}")
    lines.append(f"- Columns: {snap['column_count']}")
    m = audit["manifest"]
    lines.append(f"- Manifest match: {m['matches_snapshot']}")
    lines.append("")
    lines.append("## Unique counts")
    lines.append("")
    lines.append(f"- Unique `kepoi_name`: {uniq['unique_kepoi_name']}")
    lines.append(f"- Unique `kepid`: {uniq['unique_kepid']}")
    lines.append(f"- Targets with multiple KOIs: {dups['targets_with_multiple_kois']}")
    lines.append(f"- Max KOIs per target: {dups['max_kois_per_target']}")
    lines.append("")
    lines.append("## Disposition distributions")
    lines.append("")
    for col in ["koi_disposition", "koi_pdisposition"]:
        lines.append(f"### {col}")
        lines.append("")
        lines.append("| Value | Count | Percent |")
        lines.append("|---|---:|---:|")
        total = snap["row_count"]
        for k, v in audit["distributions"][col].items():
            pct = (v / total * 100) if total else 0.0
            lines.append(f"| {k} | {v} | {pct:.2f}% |")
        lines.append("")
    lines.append("## Disagreement")
    lines.append("")
    lines.append(
        f"- Rows where `koi_disposition != koi_pdisposition`: "
        f"{dis['count']} ({dis['percent']:.2f}%)"
    )
    lines.append("")
    lines.append("## Cross-tabulation (koi_disposition rows × koi_pdisposition cols)")
    lines.append("")
    lines.append("```text")
    lines.append(crosstab.to_string())
    lines.append("```")
    lines.append("")
    lines.append("## Missingness (relevant columns)")
    lines.append("")
    lines.append("| Column | Missing | Percent |")
    lines.append("|---|---:|---:|")
    for row in audit["missingness_relevant_columns"]:
        pct = row["missing_percent"]
        pct_str = f"{pct:.2f}%" if pct is not None else "N/A"
        lines.append(f"| {row['column']} | {row['missing_count']} | {pct_str} |")
    lines.append("")
    lines.append("## Duplicates")
    lines.append("")
    lines.append(
        f"- Duplicate `kepoi_name` rows: {dups['duplicate_kepoi_name_rows']} "
        f"(extra duplicate values: {dups['duplicate_kepoi_name_values']})"
    )
    lines.append(f"- Rows in duplicated-`kepid` groups: {dups['duplicate_kepid_rows']}")
    lines.append(f"- Unique `kepid`: {dups['unique_kepid_count']}")
    lines.append("")
    lines.append("## Disagreement examples (first 20 by original order)")
    lines.append("")
    lines.append("| kepoi_name | kepid | koi_disposition | koi_pdisposition |")
    lines.append("|---|---:|---|---|")
    for r in dis["sample"]:
        lines.append(
            f"| {r.get('kepoi_name')} | {r.get('kepid')} | "
            f"{r.get('koi_disposition')} | {r.get('koi_pdisposition')} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    for n in audit["notes"]:
        lines.append(f"- {n}")
    lines.append("")
    lines.append("*D-001 remains open pending human review.*")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit KOI disposition columns in the downloaded snapshot."
    )
    parser.add_argument(
        "--csv",
        default="data/raw/koi/koi_cumulative_20261127T121456Z.csv",
        help="Path to raw KOI CSV",
    )
    parser.add_argument(
        "--manifest",
        default="data/manifests/koi_cumulative_20261127T121456Z.manifest.json",
        help="Path to manifest JSON",
    )
    parser.add_argument("--out-dir", default="reports/experiments", help="Output directory")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)

    df = load_snapshot(csv_path)
    audit = build_audit(df, csv_path, manifest_path)
    paths = write_reports(audit, df, out_dir)

    print(
        json.dumps(
            {
                "ok": True,
                "outputs": paths,
                "rows": audit["snapshot"]["row_count"],
                "disagree": audit["disagreement"]["count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())