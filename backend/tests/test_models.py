"""Invariants and legacy-equivalence tests for the transition kernels."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from evoprobe.models import (
    DEFAULT_GRIDS,
    HYPOTHESES,
    Hypothesis,
    expected_frequency,
    transition_matrix,
)


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
@pytest.mark.parametrize("m", [1, 10])
def test_rows_are_distributions(hypothesis: Hypothesis, m: int) -> None:
    for parameters in DEFAULT_GRIDS[hypothesis]:
        matrix = transition_matrix(m, hypothesis, parameters)
        assert matrix.shape == (m + 1, m + 1)
        assert np.all(matrix >= 0.0)
        np.testing.assert_allclose(matrix.sum(axis=1), np.ones(m + 1), atol=1e-12)


def test_drift_fixation_states_are_absorbing() -> None:
    matrix = transition_matrix(8, Hypothesis.drift, ())
    np.testing.assert_allclose(matrix[0], np.eye(9)[0])
    np.testing.assert_allclose(matrix[-1], np.eye(9)[-1])


def test_positive_selection_increases_expected_frequency() -> None:
    assert expected_frequency(Hypothesis.selection, 0.3, (0.03,)) > 0.3
    assert expected_frequency(Hypothesis.selection, 0.3, (-0.03,)) < 0.3


def test_mutation_moves_toward_equilibrium() -> None:
    assert expected_frequency(Hypothesis.mutation, 0.2, (0.01, 0.01)) > 0.2
    assert expected_frequency(Hypothesis.mutation, 0.8, (0.01, 0.01)) < 0.8


def test_migration_pulls_toward_source() -> None:
    assert expected_frequency(Hypothesis.migration, 0.2, (0.1, 0.8)) > 0.2
    assert expected_frequency(Hypothesis.migration, 0.8, (0.1, 0.2)) < 0.8


def test_rejects_wrong_parameter_arity() -> None:
    with pytest.raises(ValueError, match="expects 1 parameter"):
        transition_matrix(5, Hypothesis.selection, ())


def test_rejects_invalid_rate() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        transition_matrix(5, Hypothesis.mutation, (1.5, 0.0))


def test_selection_coefficient_must_exceed_minus_one() -> None:
    with pytest.raises(ValueError, match="greater than -1"):
        transition_matrix(5, Hypothesis.selection, (-1.0,))


@given(
    m=st.integers(min_value=1, max_value=25),
    s=st.floats(min_value=-0.9, max_value=0.9),
)
def test_property_rows_sum_to_one(m: int, s: float) -> None:
    matrix = transition_matrix(m, Hypothesis.selection, (s,))
    np.testing.assert_allclose(matrix.sum(axis=1), np.ones(m + 1), atol=1e-10)


def test_matches_legacy_simulation_kernels() -> None:
    """Bridge test: the rebuilt kernels are numerically identical to the old stack."""
    from evoprobe.simulation.migration import (
        MigrationConfig,
        migration_transition_matrix,
    )
    from evoprobe.simulation.mutation import MutationConfig, mutation_transition_matrix
    from evoprobe.simulation.selection import (
        SelectionConfig,
        selection_transition_matrix,
    )
    from evoprobe.simulation.wright_fisher import (
        WrightFisherConfig,
    )
    from evoprobe.simulation.wright_fisher import (
        transition_matrix as legacy_drift_matrix,
    )

    m = 8
    baseline = WrightFisherConfig.haploid(m)
    np.testing.assert_allclose(
        transition_matrix(m, Hypothesis.drift, ()), legacy_drift_matrix(baseline)
    )
    np.testing.assert_allclose(
        transition_matrix(m, Hypothesis.selection, (0.03,)),
        selection_transition_matrix(SelectionConfig(baseline, 0.03)),
    )
    np.testing.assert_allclose(
        transition_matrix(m, Hypothesis.mutation, (0.01, 0.02)),
        mutation_transition_matrix(MutationConfig(baseline, 0.01, 0.02)),
    )
    np.testing.assert_allclose(
        transition_matrix(m, Hypothesis.migration, (0.1, 0.8)),
        migration_transition_matrix(MigrationConfig(baseline, 0.1, 0.8)),
    )
