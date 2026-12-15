"""Tests for identifiability diagnostics and prior-sensitivity reporting."""

from __future__ import annotations

import math

from evoprobe.inference.comparison import (
    ModelComparisonResult,
    ParameterPosterior,
    normalize_family_posterior,
    normalize_prior,
)
from evoprobe.inference.diagnostics import (
    diagnose,
    posterior_entropy,
    prior_sensitivity,
)
from evoprobe.models import DEFAULT_GRIDS, HYPOTHESES, Hypothesis, ParameterGrid


def _uniform_parameter_posteriors() -> dict[Hypothesis, tuple[ParameterPosterior, ...]]:
    return {
        hypothesis: tuple(
            ParameterPosterior(
                parameters=parameters,
                log_evidence=0.0,
                posterior=1.0 / len(DEFAULT_GRIDS[hypothesis]),
            )
            for parameters in DEFAULT_GRIDS[hypothesis]
        )
        for hypothesis in HYPOTHESES
    }


def _comparison(
    log_evidence: dict[Hypothesis, float],
    parameter_posteriors: dict[Hypothesis, tuple[ParameterPosterior, ...]] | None = None,
    grids: dict[Hypothesis, ParameterGrid] | None = None,
) -> ModelComparisonResult:
    prior = normalize_prior(None)
    posterior, log_marginal = normalize_family_posterior(log_evidence, prior)
    return ModelComparisonResult(
        log_evidence=log_evidence,
        posterior=posterior,
        log_marginal=log_marginal,
        parameter_posteriors=parameter_posteriors or _uniform_parameter_posteriors(),
        family_prior=prior,
        grids=grids or dict(DEFAULT_GRIDS),
    )


def test_entropy_of_uniform_posterior() -> None:
    entropy = posterior_entropy({hypothesis: 0.25 for hypothesis in HYPOTHESES})
    assert math.isclose(entropy, math.log(4))


def test_boundary_initial_state_warns() -> None:
    diagnostics = diagnose(
        _comparison({hypothesis: 0.0 for hypothesis in HYPOTHESES}),
        m=100,
        initial_copies=0,
    )
    assert any("loss" in warning for warning in diagnostics.warnings)
    assert any("fixation" in warning for warning in diagnose(
        _comparison({hypothesis: 0.0 for hypothesis in HYPOTHESES}),
        m=100,
        initial_copies=100,
    ).warnings)


def test_dispersed_posterior_warns() -> None:
    diagnostics = diagnose(
        _comparison({hypothesis: 0.0 for hypothesis in HYPOTHESES}),
        m=100,
        initial_copies=50,
    )
    assert any("dispersed" in warning for warning in diagnostics.warnings)
    assert any("log unit" in warning for warning in diagnostics.warnings)


def test_decisive_posterior_has_no_weak_evidence_warning() -> None:
    log_evidence = {
        Hypothesis.drift: 0.0,
        Hypothesis.selection: -50.0,
        Hypothesis.mutation: -50.0,
        Hypothesis.migration: -50.0,
    }
    diagnostics = diagnose(_comparison(log_evidence), m=100, initial_copies=50)
    assert not any("log unit" in warning for warning in diagnostics.warnings)
    assert diagnostics.max_posterior_hypothesis is Hypothesis.drift


def test_grid_boundary_warning() -> None:
    selection_entries = tuple(
        ParameterPosterior(
            parameters=parameters, log_evidence=0.0, posterior=1.0 if index == 0 else 0.0
        )
        for index, parameters in enumerate(DEFAULT_GRIDS[Hypothesis.selection])
    )
    parameter_posteriors = _uniform_parameter_posteriors()
    parameter_posteriors[Hypothesis.selection] = selection_entries
    diagnostics = diagnose(
        _comparison(
            {hypothesis: 0.0 for hypothesis in HYPOTHESES},
            parameter_posteriors=parameter_posteriors,
        ),
        m=100,
        initial_copies=50,
    )
    assert any("edge of the fixed grid" in warning for warning in diagnostics.warnings)


def test_prior_sensitivity_is_zero_for_degenerate_posterior() -> None:
    comparison = _comparison(
        {
            Hypothesis.drift: 0.0,
            Hypothesis.selection: -1000.0,
            Hypothesis.mutation: -1000.0,
            Hypothesis.migration: -1000.0,
        }
    )
    assert all(value < 1e-9 for value in prior_sensitivity(comparison).values())


def test_prior_sensitivity_is_positive_for_equal_evidence() -> None:
    comparison = _comparison({hypothesis: 0.0 for hypothesis in HYPOTHESES})
    assert all(value > 0.0 for value in prior_sensitivity(comparison).values())
