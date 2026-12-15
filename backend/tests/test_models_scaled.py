"""Unit-conversion and diffusion-limit tests for the scaled parameterization."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evoprobe.models import (
    HYPOTHESES,
    SCALED_GRIDS,
    Hypothesis,
    ParameterScale,
    resolve_grids,
    to_raw,
    to_scaled,
    transition_matrix,
)


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
@pytest.mark.parametrize("m", [100])
def test_scaled_round_trip(hypothesis: Hypothesis, m: int) -> None:
    for scaled in SCALED_GRIDS[hypothesis]:
        raw = to_raw(hypothesis, scaled, m)
        assert to_scaled(hypothesis, raw, m) == pytest.approx(scaled)


def test_unrepresentable_selection_grid_raises() -> None:
    with pytest.raises(ValueError, match="<= -1"):
        to_raw(Hypothesis.selection, (-10.0,), 10)


def test_raw_grids_are_the_documented_default() -> None:
    assert resolve_grids(ParameterScale.raw, 100)[Hypothesis.drift] == ((),)


def test_diffusion_grids_preserve_scaled_values() -> None:
    m = 100
    grids = resolve_grids(ParameterScale.diffusion, m)
    for hypothesis in HYPOTHESES:
        assert grids[hypothesis] == tuple(
            to_raw(hypothesis, parameters, m) for parameters in SCALED_GRIDS[hypothesis]
        )


def test_scaled_selection_rejects_coefficient_at_or_below_minus_one() -> None:
    with pytest.raises(ValueError, match="<= -1"):
        to_raw(Hypothesis.selection, (-10.0,), 5)


def test_transition_matrix_consumes_raw_units() -> None:
    m = 20
    raw = to_raw(Hypothesis.selection, (3.0,), m)
    np.testing.assert_allclose(
        transition_matrix(m, Hypothesis.selection, raw),
        transition_matrix(m, Hypothesis.selection, (3.0 / m,)),
    )


def test_diffusion_limit_moments_converge_to_generator() -> None:
    """At fixed gamma, one-step mean/variance errors shrink as O(1/M)."""
    gamma = 3.0
    index = 6
    errors: list[float] = []
    for m in (50, 200, 800):
        p = index / m if m > index else 0.3
        row_index = int(round(p * m))
        p = row_index / m
        matrix = transition_matrix(
            m, Hypothesis.selection, to_raw(Hypothesis.selection, (gamma,), m)
        )
        states = np.arange(m + 1) / m
        row = matrix[row_index]
        mean = float(row @ states)
        variance = float(row @ (states - mean) ** 2)
        expected_mean = p + gamma * p * (1.0 - p) / m
        expected_variance = p * (1.0 - p) / m
        assert math.isclose(variance, expected_variance, rel_tol=0.05)
        errors.append(abs(mean - expected_mean) + abs(variance - expected_variance))
    assert errors[-1] < errors[0] / 5.0
