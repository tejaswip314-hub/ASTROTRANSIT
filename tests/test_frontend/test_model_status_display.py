"""Phase 21 frontend model-status display tests.

The Navbar, Overview dashboard and ML page must consume the unified
backend contract: Phase 5 serving state (loaded/verified only when the
backend verified it) shown separately from the Phase 19A training-only
experiment (completed, not served, no threshold/performance claim). No
stale "untrained" / blanket "no model available" / fabricated values.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


FRONTEND_FILES = [
    "frontend/src/api/client.ts",
    "frontend/src/types/index.ts",
    "frontend/src/components/layout/Navbar.tsx",
    "frontend/src/pages/OverviewDashboard.tsx",
    "frontend/src/pages/MachineLearningPage.tsx",
    "frontend/src/pages/TransitAnalysis.tsx",
]


def test_no_untrained_or_fabricated_fallback_anywhere() -> None:
    for rel in FRONTEND_FILES:
        text = read(rel).lower()
        assert "untrained" not in text, rel
        assert "v1-unvalidated" not in text, rel
        assert "pending-training-pipeline" not in text, rel
    client = read("frontend/src/api/client.ts")
    # Offline fallback must not invent a threshold.
    assert "threshold: 0.5" not in client
    assert "threshold: null" in client
    assert "has not completed CNN training" not in client


def test_types_expose_unified_contract() -> None:
    types = read("frontend/src/types/index.ts")
    assert "export interface ServingModelStatus" in types
    assert "export interface TrainingExperimentStatus" in types
    assert "export interface ModelStatus" in types
    assert "serving_model: ServingModelStatus" in types
    assert "training_experiment: TrainingExperimentStatus" in types
    # Nullable metrics threshold (no scientifically selected threshold exists).
    assert "threshold: number | null" in types
    assert "experimental_not_domain_validated" in types
    # model_status carried on all three endpoint payloads.
    assert types.count("model_status?: ModelStatus") == 3


def test_navbar_distinguishes_serving_states() -> None:
    navbar = read("frontend/src/components/layout/Navbar.tsx")
    assert "serving_model" in navbar
    assert "SERVING MODEL LOADED (EXPERIMENTAL)" in navbar
    assert "SERVING VERIFIED — NOT LOADED (EXP.)" in navbar
    assert "MODEL LOADABLE (EXPERIMENTAL)" not in navbar
    assert "MODEL UNAVAILABLE" not in navbar


def test_overview_shows_both_artifacts_separately() -> None:
    overview = read("frontend/src/pages/OverviewDashboard.tsx")
    assert "model_status" in overview
    assert "serving_model" in overview
    assert "training_experiment" in overview
    assert "Phase 19A dual-branch training completed" in overview
    assert "not served" in overview
    assert "No scientifically selected threshold or performance claim" in overview
    assert "Backend reports CNN checkpoint loadable" not in overview
    assert "CNN inference unavailable / not loadable" not in overview


def test_ml_page_reports_both_artifacts_honestly() -> None:
    ml = read("frontend/src/pages/MachineLearningPage.tsx")
    assert "STATUS: NO VERIFIED ARTEFACT AVAILABLE" not in ml
    assert "MODEL STATUS: SERVING AND TRAINING ARTIFACTS REPORTED SEPARATELY" in ml
    assert "Phase 5 AstroNet-derived checkpoint" in ml
    assert "Phase 19A training experiment (ASTROTRANSIT dual-branch)" in ml
    assert "not served" in ml
    assert "no scientifically selected threshold or performance claim" in ml
    assert "DOMAIN VALIDATION PENDING" in ml
    # Stale single-branch 256-window architecture removed.
    assert "Fixed 256-Sample Window" not in ml
    assert "global_view (2001, 1)" in ml
    assert "local_view (201, 1)" in ml
    # The deliberate sandbox stays explicitly labelled as simulated.
    assert "BENCHMARK SIMULATION DEMO — UNVALIDATED" in ml


def test_client_consumes_model_status() -> None:
    client = read("frontend/src/api/client.ts")
    assert "model_status" not in client or "Backend unavailable" in client
    # Fallback identity is honest about being unable to determine status.
    assert "backend_unavailable" in client
    assert "experimental_not_domain_validated" in client
