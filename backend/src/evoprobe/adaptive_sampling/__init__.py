"""Adaptive sampling and expected-information-gain utilities."""

from evoprobe.adaptive_sampling.eig import (
    EIG_NEAR_TIE_TOLERANCE,
    EIG_TIE_TOLERANCE,
    EIGCandidate,
    EIGResult,
    expected_information_gain,
)

__all__ = [
    "EIG_NEAR_TIE_TOLERANCE",
    "EIG_TIE_TOLERANCE",
    "EIGCandidate",
    "EIGResult",
    "expected_information_gain",
]
