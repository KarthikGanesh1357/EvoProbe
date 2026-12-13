from __future__ import annotations

import math

import numpy as np
import pytest

from evoprobe.adaptive_sampling.eig import (
    EIG_NEAR_TIE_TOLERANCE,
    EIG_TIE_TOLERANCE,
    EIG_UNITS,
    EIGCandidate,
    EIGResult,
    _predictive_log_probabilities,
    expected_information_gain,
    nats_to_bits,
)
from evoprobe.inference.hmm import (
    Observation,
    ObservationSeries,
    binomial_log_pmf,
    compare_models,
)
from evoprobe.simulation.wright_fisher import WrightFisherConfig, transition_matrix


def _series(config: WrightFisherConfig) -> ObservationSeries:
    return ObservationSeries(
        initial_copies=config.allele_copy_count // 5,
        observations=(
            Observation(generation=5, focal_count=4, sample_size=8),
            Observation(generation=10, focal_count=6, sample_size=8),
        ),
    )


def test_predictive_axis_returns_one_probability_per_observed_count() -> None:
    config = WrightFisherConfig.haploid(50)
    series = _series(config)
    posterior = compare_models(config, series).posterior
    result = expected_information_gain(config, series, posterior, (15, 20), 25)

    for candidate in result.candidates:
        assert len(candidate.predictive_probabilities) == 26
        for family_predictive in candidate.family_predictive_probabilities.values():
            assert len(family_predictive) == 26
        assert math.isclose(
            sum(candidate.predictive_probabilities), 1.0, rel_tol=1e-12
        )


def test_predictive_axis_matches_manual_latent_state_mixture() -> None:
    config = WrightFisherConfig.haploid(10)
    matrix = transition_matrix(config)
    m = config.allele_copy_count
    alpha = np.zeros(m + 1)
    alpha[3] = 1.0
    gap = 4
    sample_size = 5
    future = alpha @ np.linalg.matrix_power(matrix, gap)
    expected = np.array(
        [
            sum(
                future[state] * math.exp(binomial_log_pmf(count, sample_size, state / m))
                for state in range(m + 1)
            )
            for count in range(sample_size + 1)
        ]
    )

    log_predictive = _predictive_log_probabilities(
        alpha,
        matrix,
        gap,
        sample_size,
        m,
    )
    assert log_predictive.shape == (sample_size + 1,)
    assert np.allclose(np.exp(log_predictive), expected, rtol=1e-12, atol=1e-15)


def test_eig_depends_on_future_sample_size_after_axis_fix() -> None:
    config = WrightFisherConfig.haploid(50)
    series = _series(config)
    posterior = compare_models(config, series).posterior
    low_depth = expected_information_gain(config, series, posterior, (15,), 1)
    high_depth = expected_information_gain(config, series, posterior, (15,), 25)

    assert low_depth.candidates[0].eig != pytest.approx(high_depth.candidates[0].eig)
    assert high_depth.candidates[0].eig > low_depth.candidates[0].eig


def test_eig_units_are_nats_and_bits_conversion_is_explicit() -> None:
    config = WrightFisherConfig.haploid(10)
    series = _series(config)
    posterior = compare_models(config, series).posterior
    result = expected_information_gain(config, series, posterior, (15,), 8)

    assert result.units == EIG_UNITS == "nats"
    nats = result.candidates[0].eig
    assert nats_to_bits(nats) == pytest.approx(nats / math.log(2.0))
    assert nats_to_bits(1.0) == pytest.approx(1.0 / math.log(2.0))


def test_negative_eig_estimates_are_representable_and_not_clamped() -> None:
    candidate = EIGCandidate(
        generation=10,
        eig=-1e-15,
        predictive_probabilities=(1.0,),
        family_predictive_probabilities={},
        tied_for_maximum=False,
        near_tied_for_maximum=False,
    )
    result = EIGResult(
        candidates=(candidate,),
        recommended_generation=10,
        tie_tolerance=EIG_TIE_TOLERANCE,
        near_tie_tolerance=EIG_NEAR_TIE_TOLERANCE,
    )

    assert result.candidates[0].eig == -1e-15
    assert nats_to_bits(result.candidates[0].eig) < 0.0
