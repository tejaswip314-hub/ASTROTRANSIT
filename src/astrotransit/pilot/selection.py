"""Deterministic 30-KEPID pilot target selection from approved KOI snapshot.

Selection uses catalogue metadata for diversity only. No BLS outcomes and no
catalogue ephemerides are used for filtering or ranking.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

SELECTION_SCHEMA_VERSION = "1.0"
DEFAULT_N_TARGETS = 30


@dataclass(frozen=True)
class TargetSelectionRecord:
    kepid: int
    koi_row_count: int
    koi_names: list[str]
    koi_pdispositions: list[str]
    koi_dispositions: list[str]
    has_multiple_kois: bool
    selection_group: str


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_disposition(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "<MISSING>"
    text = str(value).strip().upper()
    return text if text else "<MISSING>"


def _selection_group(pdisps: set[str]) -> str:
    clean = {p for p in pdisps if p != "<MISSING>"}
    if clean == {"CANDIDATE"}:
        return "candidate_only"
    if clean == {"FALSE POSITIVE"}:
        return "false_positive_only"
    if "CANDIDATE" in clean and "FALSE POSITIVE" in clean:
        return "mixed"
    if not clean:
        return "missing"
    return "other"


def build_target_catalog(koi_df: pd.DataFrame) -> list[TargetSelectionRecord]:
    required = {"kepid", "kepoi_name", "koi_pdisposition", "koi_disposition"}
    missing = required - set(koi_df.columns)
    if missing:
        raise ValueError(f"KOI snapshot missing required columns: {sorted(missing)}")

    records: list[TargetSelectionRecord] = []
    for kepid, group in koi_df.groupby("kepid", sort=True):
        pdisps = [_normalize_disposition(v) for v in group["koi_pdisposition"].tolist()]
        ddisps = [_normalize_disposition(v) for v in group["koi_disposition"].tolist()]
        names = [str(v) for v in group["kepoi_name"].tolist()]
        pset = set(pdisps)
        records.append(
            TargetSelectionRecord(
                kepid=int(kepid),
                koi_row_count=int(len(group)),
                koi_names=sorted(names),
                koi_pdispositions=sorted(pset),
                koi_dispositions=sorted(set(ddisps)),
                has_multiple_kois=bool(len(group) > 1),
                selection_group=_selection_group(pset),
            )
        )
    return records


def select_pilot_targets(
    koi_snapshot_path: str | Path,
    *,
    n_targets: int = DEFAULT_N_TARGETS,
    seed: int = 42,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Select exactly n_targets unique KEPIDs deterministically.

    Raises ValueError if insufficient eligible targets exist.
    """
    if n_targets < 1:
        raise ValueError("n_targets must be >= 1")
    snapshot_path = Path(koi_snapshot_path)
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"KOI snapshot not found: {snapshot_path}")

    df = pd.read_csv(snapshot_path, comment="#")
    catalog = build_target_catalog(df)
    if len(catalog) < n_targets:
        raise ValueError(
            f"Insufficient eligible KEPID targets: requested {n_targets}, available {len(catalog)}"
        )

    # Deterministic diversity-aware selection:
    # 1) stratify by selection_group; 2) within group, prioritize multi-KOI then stable RNG.
    pd.util.hash_pandas_object(pd.Series([seed]), index=False).iloc[0]
    # Use Python's random.Random for simple deterministic sampling, seeded from input seed.
    import random

    rrng = random.Random(seed)
    groups: dict[str, list[TargetSelectionRecord]] = {}
    for rec in catalog:
        groups.setdefault(rec.selection_group, []).append(rec)

    for g in groups.values():
        # deterministic shuffle with stable tiebreakers
        rrng.shuffle(g)
        g.sort(key=lambda r: (0 if r.has_multiple_kois else 1, rrng.random()))

    # proportional allocation by group size, at least 1 when group exists, capped.
    group_names = sorted(groups.keys())
    total = len(catalog)
    allocations: dict[str, int] = {}
    for name in group_names:
        allocations[name] = 0
    # initial floor proportional
    raw = {name: (len(groups[name]) / total) * n_targets for name in group_names}
    for name in group_names:
        allocations[name] = min(len(groups[name]), int(raw[name]))
    # ensure at least 1 for large groups if possible
    for name in group_names:
        if (
            allocations[name] == 0
            and len(groups[name]) > 0
            and sum(allocations.values()) < n_targets
        ):
            allocations[name] = 1
    # distribute remainder
    while sum(allocations.values()) < n_targets:
        # pick group with largest remaining fractional/available capacity
        candidates = [n for n in group_names if allocations[n] < len(groups[n])]
        if not candidates:
            break
        candidates.sort(
            key=lambda n: (
                -(raw[n] - allocations[n]),
                -len(groups[n]),
                n,
            )
        )
        allocations[candidates[0]] += 1
    # trim if over
    while sum(allocations.values()) > n_targets:
        candidates = [n for n in group_names if allocations[n] > 0]
        candidates.sort(key=lambda n: (allocations[n], -len(groups[n]), n))
        allocations[candidates[0]] -= 1

    selected: list[TargetSelectionRecord] = []
    for name in group_names:
        selected.extend(groups[name][: allocations[name]])

    # deterministic final ordering
    selected = sorted(selected, key=lambda r: r.kepid)
    if len(selected) != n_targets:
        raise ValueError(
            f"Selection produced {len(selected)} targets, expected {n_targets}; "
            "check allocation logic"
        )
    kepids = [r.kepid for r in selected]
    if len(set(kepids)) != len(kepids):
        raise ValueError("Duplicate KEPIDs in selection")

    ts = timestamp_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    checksum = sha256_file(snapshot_path)
    manifest = {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "manifest_type": "pilot_selection",
        "created_utc": ts,
        "selection": {
            "n_targets": n_targets,
            "seed": seed,
            "algorithm": "deterministic_group_stratified_v1",
            "algorithm_description": (
                "Group KEPIDs by koi_pdisposition composition; allocate proportionally with "
                "deterministic RNG (seeded Random), prioritize multi-KOI targets within groups, "
                "then select exact n_targets. No BLS outcomes or catalogue ephemerides used."
            ),
            "koi_snapshot_path": str(snapshot_path),
            "koi_snapshot_sha256": checksum,
            "koi_snapshot_row_count": int(len(df)),
            "koi_snapshot_unique_kepids": int(df["kepid"].nunique()),
        },
        "targets": [asdict(r) for r in selected],
        "summary": {
            "selected_kepids": len(selected),
            "unique_kepids": len(set(kepids)),
            "group_counts": {name: allocations[name] for name in group_names},
            "targets_with_multiple_kois": sum(1 for r in selected if r.has_multiple_kois),
        },
    }
    return manifest


def write_selection_manifest_file(manifest: dict[str, Any], path: str | Path) -> Path:
    from astrotransit.pilot.manifests import atomic_write_json

    return atomic_write_json(Path(path), manifest)