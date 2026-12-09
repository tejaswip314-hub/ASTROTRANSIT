"""Isolated AstroNet view adapter (Phase 9).

This package generates original AstroNet global/local view tensors from
validated ASTROTRANSIT preprocessed observations and BLS-derived ephemerides.
It is intentionally standalone and not wired into the production pipeline.
"""

from astrotransit.adapter.astronet_views import (
    ADAPTER_SPEC_VERSION,
    SOURCE_REFERENCE_COMMIT_SHA,
    AdapterConfig,
    AdapterError,
    build_astronet_views,
    global_view,
    local_view,
    phase_fold_and_sort_light_curve,
    phase_fold_time,
)
from astrotransit.adapter.models import AdapterFailure, AdapterResult, ViewDiagnostics

__all__ = [
    "ADAPTER_SPEC_VERSION",
    "AdapterConfig",
    "AdapterError",
    "AdapterFailure",
    "AdapterResult",
    "SOURCE_REFERENCE_COMMIT_SHA",
    "ViewDiagnostics",
    "build_astronet_views",
    "global_view",
    "local_view",
    "phase_fold_and_sort_light_curve",
    "phase_fold_time",
]
