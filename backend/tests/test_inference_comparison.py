"""Tests for marginal likelihoods, family posteriors, and synthetic recovery."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evoprobe.data import DatasetStore, Observation
from evoprobe.inference.comparison import (
    compare_models,
    normalize_family_posterior,
    normalize_log_weights,
    normalize_prior,
)
from evoprobe.models import HYPOTHESES, Hypothesis, expected_frequency


def test_normalize_log_weights_sums_to_one() -> None:
    normalizer, weights = normalize_log_weights([0.0, -1.0, -2.0])
    assert math.isclose(sum(weights), 1.0)
    expected = math.log(sum(math.exp(value) for value in (0.0, -1.0, -2.0)))
    assert math.isclose(normalizer, expected)


def test_normalize_log_weights_all_negative_infinity() -> None:
    normalizer, weights = normalize_log_weights([-math.inf, -math.inf])
    assert normalizer == -math.inf
    assert weights == (0.0, 0.0)


def test_equal_evidence_gives_uniform_posterior() -> None:
    posterior, _ = normalize_family_posterior(
        {hypothesis: -5.0 for hypothesis in HYPOTHESES}, normalize_prior(None)
    )
    for hypothesis in HYPOTHESES:
        assert math.isclose(posterior[hypothesis], 0.25)


def test_compare_models_normalizes_families_and_parameters() -> None:
    record = DatasetStore().get("example_surveillance")
    comparison = compare_models(100, record.observations, 15)
    assert math.isclose(sum(comparison.posterior.values()), 1.0)
    for hypothesis in HYPOTHESES:
        entries = comparison.parameter_posteriors[hypothesis]
        assert math.isclose(sum(entry.posterior for entry in entries), 1.0)


def test_compare_models_rejects_incomplete_grids() -> None:
    record = DatasetStore().get("example_surveillance")
    with pytest.raises(ValueError, match="four candidate models"):
        compare_models(100, record.observations, 15, grids={Hypothesis.drift: ((),)})


def test_compare_models_custom_prior_reweights():
    record = DatasetStore().get("example_surveillance")
    prior = {hypothesis: 0.0 for hypothesis in HYPOTHESES}
    prior[Hypothesis.drift] = 1.0
    comparison = compare_models(100, record.observations, 15, family_prior=prior)
    assert comparison.posterior[Hypothesis.drift] == 1.0


def _simulated_series(
    hypothesis: Hypothesis,
    parameters: tuple[float, ...],
    *,
    m: int = 100,
    initial_copies: int = 20,
    generations: int = 50,
    sample_size: int = 1000,
    seed: int = 7,
) -> tuple[Observation, ...]:
    rng = np.random.default_rng(seed)
    copies = initial_copies
    observations = []
    for generation in range(1, generations + 1):
        p = expected_frequency(hypothesis, copies / m, parameters)
        copies = int(rng.binomial(m, p))
        focal = int(rng.binomial(sample_size, copies / m))
        observations.append(
            Observation(generation=generation, focal_count=focal, sample_size=sample_size)
        )
    return tuple(observations)


def test_recovers_migration_from_simulated_data() -> None:
    """Migration at the strongest grid point is identifiable at this scale.

    Selection is deliberately not asserted here: measured recovery at M=100 is near
    chance, which is a documented limitation rather than a test to force.
    """
    observations = _simulated_series(Hypothesis.migration, (0.1, 0.8))
    comparison = compare_models(100, observations, 20)
    best = max(HYPOTHESES, key=lambda hypothesis: comparison.posterior[hypothesis])
    assert best is Hypothesis.migration
