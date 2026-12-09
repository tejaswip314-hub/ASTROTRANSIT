from __future__ import annotations

import json
import subprocess
import sys


def test_select_targets_cli_offline(project_root, tmp_path):
    snapshot = project_root / "data/raw/koi/koi_cumulative_20261127T121456Z.csv"
    out = tmp_path / "sel.json"
    cmd = [
        sys.executable,
        str(project_root / "scripts/pilot_workflow.py"),
        "select-targets",
        "--koi-snapshot",
        str(snapshot),
        "--out",
        str(out),
        "--n-targets",
        "30",
        "--seed",
        "42",
    ]
    res = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["summary"]["selected_kepids"] == 30
    assert payload["summary"]["unique_kepids"] == 30


def test_inspect_mast_availability_blocked_without_auth(project_root, tmp_path):
    # create minimal selection manifest
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"targets": [{"kepid": 123}]}), encoding="utf-8")
    out = tmp_path / "avail.json"
    cmd = [
        sys.executable,
        str(project_root / "scripts/pilot_workflow.py"),
        "inspect-mast-availability",
        "--selection-manifest",
        str(sel),
        "--out",
        str(out),
    ]
    res = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True, check=False)
    assert res.returncode != 0
    assert "blocked" in (res.stdout + res.stderr).lower()
    assert not out.exists()


def test_bls_approved_config_values(project_root):
    from astrotransit.search.config import load_search_config

    cfg = load_search_config(project_root / "config/search.yaml")
    assert cfg.period_min_days == 0.5
    assert cfg.duration_max_hours == 11.0