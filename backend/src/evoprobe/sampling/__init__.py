"""Adaptive sampling: exact expected information gain and candidate recommendation."""

from evoprobe.sampling.eig import (
    DEFAULT_NEAR_TIE_TOLERANCE,
    DEFAULT_TIE_TOLERANCE,
    CandidateEIG,
    EIGResult,
    expected_information_gain,
    recommend_sampling,
)

__all__ = [
    "DEFAULT_NEAR_TIE_TOLERANCE",
    "DEFAULT_TIE_TOLERANCE",
    "CandidateEIG",
    "EIGResult",
    "expected_information_gain",
    "recommend_sampling",
]
