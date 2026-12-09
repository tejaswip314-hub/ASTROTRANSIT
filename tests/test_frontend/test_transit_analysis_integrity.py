from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_transit_analysis_has_persistent_illustrative_disclosure():
    # Phase 15 Step 6 (documented narrow correction): the disclosure intent is
    # unchanged, but three former exact phrases ("Catalogue-sourced parameters",
    # "Synthetic observations", "Illustrative analytic transit models",
    # "Actual ASTROTRANSIT pipeline outputs") were reworded in the Phase 11/12
    # UI. Equivalent honesty strings currently present are asserted instead;
    # no disclosure requirement is dropped.
    text = read("frontend/src/pages/TransitAnalysis.tsx")
    assert "Illustrative demo data" in text
    assert "not actual pipeline output" in text
    assert "synthetic demonstrations" in text
    assert "NASA FITS observations" in text
    assert "ASTROTRANSIT BLS discoveries" in text
    assert "trained CNN predictions" in text
    assert "Catalogue-sourced" in text
    assert "Parameter Provenance (selected target)" in text
    assert "not measured by this UI/pipeline run" in text
    assert "Synthetic (generated)" in text
    assert "Illustrative BLS-like spectrum" in text
    assert "Real backend FITS analysis (Phase 11)" in text


def test_light_curve_labels_are_explicitly_synthetic():
    text = read("frontend/src/components/charts/LightCurvePlot.tsx")
    assert "Synthetic normalized flux (PDCSAP_FLUX-like)" in text
    assert "Simulated quality flags" in text
    assert "Synthetic nominal samples" in text
    assert "Simulated transit samples" in text
    # old misleading labels must not remain
    normalized_label = "Synthetic normalized flux (PDCSAP_FLUX-like)"
    assert "Normalized PDCSAP_FLUX" not in text.replace(normalized_label, "")
    assert "SAP_QUALITY Flagged" not in text
    assert "> Nominal<" not in text
    assert "> Transit Point<" not in text


def test_phase_fold_labels_are_explicitly_illustrative():
    text = read("frontend/src/components/charts/PhaseFoldedPlot.tsx")
    assert "Synthetic cadence samples" in text
    assert "Synthetic binned means" in text
    assert "Illustrative analytic transit model" in text
    assert "Illustrative model depth (catalogue value, not measured from NASA observations)" in text
    assert "Kepler Cadences" not in text
    assert "Binned Means" not in text


def test_bls_chart_is_clearly_illustrative_and_config_audited():
    text = read("frontend/src/components/charts/BLSPeriodogram.tsx")
    assert "Illustrative Demo" in text
    assert "Illustrative peak" in text
    assert "Illustrative S/N" in text
    assert "not an independent ASTROTRANSIT BLS discovery run" in text
    # config/search.yaml audit: period 0.5-300 days; duration 1.0-11.0 hours (D-012)
    assert "period 0.5?300.0 days" in text
    assert "transit-duration grid 1.0?11.0 hours" in text
    assert "D-012" in text
    # must not confuse min period days as duration hours
    assert "0.5h?11.0h duration range" not in text
    assert "0.5h" not in text


def test_upload_ui_is_enabled_with_experimental_labeling_and_no_fabricated_prediction():
    # Phase 15 Step 6 (documented narrow correction): this test formerly
    # asserted a disabled upload ("Model inference is currently unavailable...").
    # That behavior was intentionally replaced in Phases 11-12 (commit
    # 38d2414) once the verified checkpoint was integrated: upload is now an
    # enabled optional path whose scores are labeled experimental raw outputs.
    # The honesty requirements are preserved and updated below; no fabricated
    # prediction, threshold, or binary classification may be promised.
    text = read("frontend/src/pages/TransitAnalysis.tsx")
    backend_ready = (
        "Backend ready. CNN checkpoint is loadable (experimental; not "
        "ASTROTRANSIT-domain scientifically validated)."
    )
    assert backend_ready in text
    assert "experimental raw model outputs only" in text
    assert "manual FITS upload remains available as an optional advanced path" in text
    # real backend analysis call (no legacy /predict simulation)
    assert "apiClient.analyzeFits" in text
    assert "apiClient.predict" not in text
    # no threshold / binary-classification promise and no fabricated rendering
    assert "planetary_candidate_like" not in text
    assert "threshold" not in text.lower()
    assert "predictionResult" not in text
    assert "Model Score" not in text
    assert "Prediction Response" not in text


def test_parameter_provenance_panel_is_present_and_honest():
    text = read("frontend/src/pages/TransitAnalysis.tsx")
    assert "Parameter Provenance (selected target)" in text
    assert "Catalogue-sourced" in text
    assert "NASA Exoplanet Archive KOI cumulative snapshot" in text
    assert "not measured by this UI/pipeline run" in text
    assert "Synthetic (generated)" in text
    assert "computeBLSSpectrum" in text
    assert "generateTransitLightCurve" in text
    # no claim of measured results
    lowered = text.lower().replace("not measured from nasa observations", "")
    assert "measured from nasa observations" not in lowered
