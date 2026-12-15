"""Tests for the combined-mechanism kernel and its parameter grid."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evoprobe.models import (
    CombinedParameters,
    combined_expected_frequency,
    combined_parameter_grid,
    combined_transition_matrix,
)


def test_operator_order_is_mutation_migration_selection() -> None:
    p = 0.2
    parameters = CombinedParameters(
        selection_coefficient=0.1,
        forward_mutation_rate=0.05,
        backward_mutation_rate=0.02,
        migration_rate=0.3,
        source_frequency=0.7,
    )
    p_mut = p * (1.0 - 0.02) + (1.0 - p) * 0.05
    p_mig = (1.0 - 0.3) * p_mut + 0.3 * 0.7
    expected = p_mig * (1.0 + 0.1) / (1.0 + 0.1 * p_mig)
    assert math.isclose(combined_expected_frequency(p, parameters), expected)


def test_grid_is_the_cartesian_product() -> None:
    grid = combined_parameter_grid()
    assert len(grid) == 5 * 5 * 5 == 125
    assert len(set(grid)) == 125
    assert CombinedParameters() in grid


def test_activation_signature() -> None:
    parameters = CombinedParameters(
        selection_coefficient=0.01,
        forward_mutation_rate=0.0,
        backward_mutation_rate=0.0,
        migration_rate=0.05,
        source_frequency=0.2,
    )
    assert parameters.activation_signature() == (False, True, True)


def test_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="greater than -1"):
        CombinedParameters(selection_coefficient=-1.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        CombinedParameters(migration_rate=1.5)


def test_transition_rows_are_distributions() -> None:
    parameters = CombinedParameters(
        selection_coefficient=0.03,
        forward_mutation_rate=0.01,
        backward_mutation_rate=0.01,
        migration_rate=0.05,
        source_frequency=0.8,
    )
    matrix = combined_transition_matrix(10, parameters)
    assert matrix.shape == (11, 11)
    assert np.all(matrix >= 0.0)
    np.testing.assert_allclose(matrix.sum(axis=1), np.ones(11), atol=1e-12)


def test_matches_legacy_combined_kernel() -> None:
    """Bridge test: identical to the old combined kernel (same operator order)."""
    from evoprobe.simulation.combined import (
        CombinedConfig,
    )
    from evoprobe.simulation.combined import (
        combined_transition_matrix as legacy_matrix,
    )

    m = 8
    parameters = CombinedParameters(
        selection_coefficient=0.03,
        forward_mutation_rate=0.01,
        backward_mutation_rate=0.02,
        migration_rate=0.1,
        source_frequency=0.8,
    )
    legacy = CombinedConfig.haploid(
        population_size=m,
        selection_coefficient=parameters.selection_coefficient,
        forward_mutation_rate=parameters.forward_mutation_rate,
        backward_mutation_rate=parameters.backward_mutation_rate,
        migration_rate=parameters.migration_rate,
        source_frequency=parameters.source_frequency,
    )
    np.testing.assert_allclose(
        combined_transition_matrix(m, parameters), legacy_matrix(legacy)
    )
