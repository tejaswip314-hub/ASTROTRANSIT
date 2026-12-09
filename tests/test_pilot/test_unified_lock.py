import json
import os
import subprocess
import sys
from pathlib import Path


def test_process_unified_d008_refuses_active_lock(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    lock = {
        "run_id": "test",
        "pid": os.getpid(),  # alive pid
        "ppid": os.getppid(),
        "command": "process-unified-d008",
        "created_utc": "2026-11-29T00:00:00Z",
        "out_dir": str(out_dir),
        "argv": [],
    }
    (out_dir / ".run_lock.json").write_text(json.dumps(lock), encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "scripts/pilot_workflow.py",
        "process-unified-d008",
        "--download-manifest",
        "data/manifests/pilot_download_manifest_20261129T012221Z.json",
        "--download-manifest-sha256",
        "423dc90ccbbd0859507799519fc903b9a4b0c82075f2cb02ea8df0e8a559dadf",
        "--koi-catalogue",
        "data/raw/koi/koi_cumulative_20261127T121456Z.csv",
        "--out-dir",
        str(out_dir),
        "--dataset-id",
        "lock_test",
    ]
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0
    combined = (r.stdout or "") + (r.stderr or "")
    assert "active run lock" in combined
