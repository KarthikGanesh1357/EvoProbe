"""Weighted quantiles for discrete posterior distributions."""

from __future__ import annotations

import numpy as np

from evoprobe.core.validation import require_finite_real


def weighted_quantile(
    values: np.ndarray, probabilities: np.ndarray, q: float
) -> float:
    """Inverse-CDF weighted quantile with no interpolation.

    Finds the smallest index whose cumulative weight reaches ``q`` and returns that
    value. Weights need not sum to one; they are normalized when their total is not
    already one.
    """
    q = require_finite_real(q, "q")
    if len(values) == 0:
        raise ValueError("Cannot compute quantile of empty sample")
    if len(values) != len(probabilities):
        raise ValueError("values and probabilities must have equal lengths")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if (probabilities < 0.0).any():
        raise ValueError("probabilities must be non-negative")
    total = float(probabilities.sum())
    if total == 0.0:
        raise ValueError("Total probability is zero after normalization")
    if not np.isclose(total, 1.0):
        probabilities = probabilities / total
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_probabilities = probabilities[order]
    cdf = np.cumsum(sorted_probabilities)
    q = max(0.0, min(1.0, q))
    if q <= cdf[0]:
        return float(sorted_values[0])
    if q >= cdf[-1]:
        return float(sorted_values[-1])
    index = int(np.searchsorted(cdf, q, side="left"))
    index = min(index, len(sorted_values) - 1)
    return float(sorted_values[index])
