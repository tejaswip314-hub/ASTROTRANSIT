"""Post-discovery KOI matching (D-011)."""

from astrotransit.matching.config import load_matching_config
from astrotransit.matching.matcher import match_bls_candidates
from astrotransit.matching.models import (
    CandidateMatchResult,
    MatchEvidence,
    MatchingConfig,
    MatchingReport,
)

__all__ = [
    "CandidateMatchResult",
    "MatchEvidence",
    "MatchingConfig",
    "MatchingReport",
    "load_matching_config",
    "match_bls_candidates",
]
