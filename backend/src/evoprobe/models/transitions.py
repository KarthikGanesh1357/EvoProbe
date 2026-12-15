"""One-generation transition kernels for each model family.

The latent state is the number of focal allele copies ``X_t`` in ``0..M``. Each mechanism
maps the current frequency ``p`` deterministically (``f(p)``), and Wright-Fisher
resampling draws ``X_{t+1} ~ Binomial(M, f(p))``. This is the exact haploid one-step
kernel shared by simulation and inference; the mechanisms differ only in ``f``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from evoprobe.core.validation import require_finite_real, require_integer
from evoprobe.models.families import Hypothesis, ParameterSet


def _validate_copy_count(m: int) -> int:
    value = require_integer(m, "allele_copy_count")
    if value <= 0:
        raise ValueError("allele_copy_count must be positive")
    return value


def _validate_probability(value: float, name: str) -> float:
    result = require_finite_real(value, name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be between 0 and 1 inclusive, got {result}")
    return result


def _require_arity(parameters: ParameterSet, arity: int, hypothesis: Hypothesis) -> None:
    if len(parameters) != arity:
        raise ValueError(
            f"{hypothesis.value} expects {arity} parameter(s), got {len(parameters)}"
        )


def expected_frequency(
    hypothesis: Hypothesis, p: float, parameters: ParameterSet
) -> float:
    """Deterministic focal frequency after one mechanism step, before drift."""
    p = _validate_probability(p, "p")
    match hypothesis:
        case Hypothesis.drift:
            _require_arity(parameters, 0, hypothesis)
            return p
        case Hypothesis.selection:
            _require_arity(parameters, 1, hypothesis)
            s = require_finite_real(parameters[0], "selection_coefficient")
            if s <= -1.0:
                raise ValueError("selection_coefficient must be greater than -1")
            return p * (1.0 + s) / (1.0 + s * p)
        case Hypothesis.mutation:
            _require_arity(parameters, 2, hypothesis)
            u = _validate_probability(parameters[0], "forward_mutation_rate")
            v = _validate_probability(parameters[1], "backward_mutation_rate")
            return p * (1.0 - v) + (1.0 - p) * u
        case Hypothesis.migration:
            _require_arity(parameters, 2, hypothesis)
            rate = _validate_probability(parameters[0], "migration_rate")
            source = _validate_probability(parameters[1], "source_frequency")
            return (1.0 - rate) * p + rate * source
    raise ValueError(f"unknown hypothesis: {hypothesis}")


def transition_matrix(
    m: int, hypothesis: Hypothesis, parameters: ParameterSet
) -> NDArray[np.float64]:
    """Exact ``(M+1) x (M+1)`` kernel; row ``i`` is the law of ``X_{t+1} | X_t = i``."""
    m = _validate_copy_count(m)
    matrix = np.empty((m + 1, m + 1), dtype=np.float64)
    for i in range(m + 1):
        p = expected_frequency(hypothesis, i / m, parameters)
        for j in range(m + 1):
            matrix[i, j] = math.comb(m, j) * p**j * (1.0 - p) ** (m - j)
    return matrix
