"""Correctness and bounds tests for exact expected information gain."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from evoprobe.data import (
    DatasetMetadata,
    DatasetRecord,
    DatasetStore,
    Observation,
)
from evoprobe.inference.comparison import ModelComparisonResult, compare_models
from evoprobe.inference.diagnostics import posterior_entropy
from evoprobe.inference.filter import binomial_log_pmf, forward_filter, logsumexp
from evoprobe.models import HYPOTHESES, Hypothesis, transition_matrix
from evoprobe.sampling import expected_information_gain, recommend_sampling


def _tiny_record() -> DatasetRecord:
    metadata = DatasetMetadata(
        dataset_id="tiny",
        name="Tiny",
        provenance="synthetic",
        population_size=6,
        initial_copies=2,
        candidate_generations=[3, 4],
    )
    observations = (
        Observation(generation=1, focal_count=1, sample_size=4),
        Observation(generation=2, focal_count=3, sample_size=4),
    )
    return DatasetRecord(metadata=metadata, observations=observations, directory=Path("."))


def _naive_eig(
    record: DatasetRecord,
    comparison: ModelComparisonResult,
    candidate_generation: int,
    sample_size: int,
) -> float:
    metadata = record.metadata
    m = metadata.allele_copy_count
    initial_generation = metadata.baseline.generation if metadata.baseline else 0
    last = record.observations[-1].generation
    entries: list[tuple[Hypothesis, float, list[float]]] = []
    for hypothesis in HYPOTHESES:
        if comparison.posterior[hypothesis] <= 0.0:
            continue
        for entry in comparison.parameter_posteriors[hypothesis]:
            if entry.posterior <= 0.0:
                continue
            matrix = transition_matrix(m, hypothesis, entry.parameters)
            filtered = forward_filter(
                matrix,
                record.observations,
                metadata.initial_copies,
                initial_generation=initial_generation,
            )
            alpha = (
                filtered.state_probabilities
                @ np.linalg.matrix_power(matrix, candidate_generation - last)
                if candidate_generation > last
                else filtered.state_probabilities
            )
            likelihoods = []
            for y in range(sample_size + 1):
                likelihoods.append(
                    sum(
                        alpha[x] * math.exp(binomial_log_pmf(y, sample_size, x / m))
                        for x in range(m + 1)
                    )
                )
            entries.append((hypothesis, entry.posterior, likelihoods))
    families = [hypothesis for hypothesis in HYPOTHESES if any(e[0] is hypothesis for e in entries)]
    family_predictive = {
        hypothesis: [
            sum(w * likelihoods[y] for h, w, likelihoods in entries if h is hypothesis)
            for y in range(sample_size + 1)
        ]
        for hypothesis in families
    }
    prior = {hypothesis: comparison.posterior[hypothesis] for hypothesis in families}
    predictive = [
        sum(prior[hypothesis] * family_predictive[hypothesis][y] for hypothesis in families)
        for y in range(sample_size + 1)
    ]
    eig = 0.0
    for y in range(sample_size + 1):
        if predictive[y] <= 0.0:
            continue
        joint = {
            hypothesis: prior[hypothesis] * family_predictive[hypothesis][y]
            for hypothesis in families
        }
        total = sum(joint.values())
        for hypothesis in families:
            posterior = joint[hypothesis] / total
            if posterior > 0.0:
                eig += predictive[y] * posterior * math.log(posterior / prior[hypothesis])
    return eig


def test_eig_matches_naive_reference() -> None:
    record = _tiny_record()
    comparison = compare_models(6, record.observations, 2)
    result = expected_information_gain(record, comparison, [3, 4], sample_size=4)
    for candidate in result.candidates:
        expected = _naive_eig(record, comparison, candidate.generation, 4)
        assert math.isclose(candidate.eig, expected, rel_tol=1e-10, abs_tol=1e-12)


def test_predictive_distributions_normalize() -> None:
    record = _tiny_record()
    comparison = compare_models(6, record.observations, 2)
    result = expected_information_gain(record, comparison, [3, 4], sample_size=4)
    for candidate in result.candidates:
        assert math.isclose(logsumexp(candidate.predictive_log_probabilities), 0.0, abs_tol=1e-10)


def test_no_uncertainty_gives_zero_eig() -> None:
    record = _tiny_record()
    prior = {hypothesis: 0.0 for hypothesis in HYPOTHESES}
    prior[Hypothesis.drift] = 1.0
    comparison = compare_models(6, record.observations, 2, family_prior=prior)
    result = expected_information_gain(record, comparison, [3, 4], sample_size=4)
    assert all(abs(candidate.eig) < 1e-12 for candidate in result.candidates)


def test_eig_is_bounded_by_posterior_entropy() -> None:
    record = DatasetStore().get("example_surveillance")
    comparison = compare_models(
        record.metadata.allele_copy_count,
        record.observations,
        record.metadata.initial_copies,
    )
    entropy = posterior_entropy(comparison.posterior)
    result = expected_information_gain(
        record, comparison, record.metadata.candidate_generations, sample_size=20
    )
    for candidate in result.candidates:
        assert candidate.eig >= -1e-9
        assert candidate.eig <= entropy + 1e-9


def test_rejects_candidate_before_final_observation() -> None:
    record = _tiny_record()
    comparison = compare_models(6, record.observations, 2)
    with pytest.raises(ValueError, match="precede"):
        expected_information_gain(record, comparison, [1], sample_size=4)


def test_rejects_empty_candidates() -> None:
    record = _tiny_record()
    comparison = compare_models(6, record.observations, 2)
    with pytest.raises(ValueError, match="candidate"):
        expected_information_gain(record, comparison, [], sample_size=4)


def test_rejects_non_positive_sample_size() -> None:
    record = _tiny_record()
    comparison = compare_models(6, record.observations, 2)
    with pytest.raises(ValueError, match="sample_size"):
        expected_information_gain(record, comparison, [3], sample_size=0)


def test_duplicate_candidates_tie_and_recommend_first() -> None:
    record = _tiny_record()
    comparison = compare_models(6, record.observations, 2)
    result = expected_information_gain(record, comparison, [3, 3], sample_size=4)
    assert result.recommended_generation == 3
    assert result.tied_generations == (3, 3)
    assert math.isclose(result.candidates[0].eig, result.candidates[1].eig)


def test_recommend_sampling_uses_metadata_candidates_and_last_sample_size() -> None:
    record = DatasetStore().get("example_surveillance")
    comparison = compare_models(
        record.metadata.allele_copy_count,
        record.observations,
        record.metadata.initial_copies,
    )
    result = recommend_sampling(record, comparison)
    assert result.recommended_generation in record.metadata.candidate_generations
    assert result.sample_size == record.observations[-1].sample_size


def test_recommend_sampling_requires_declared_candidates() -> None:
    record = DatasetStore().get("example_surveillance")
    metadata = record.metadata.model_copy(update={"candidate_generations": []})
    without_candidates = DatasetRecord(
        metadata=metadata, observations=record.observations, directory=record.directory
    )
    comparison = compare_models(100, record.observations, 15)
    with pytest.raises(ValueError, match="candidate"):
        recommend_sampling(without_candidates, comparison)


def test_eig_is_deterministic() -> None:
    record = DatasetStore().get("example_surveillance")
    comparison = compare_models(
        record.metadata.allele_copy_count,
        record.observations,
        record.metadata.initial_copies,
    )
    first = recommend_sampling(record, comparison)
    second = recommend_sampling(record, comparison)
    assert first.recommended_generation == second.recommended_generation
    assert [candidate.eig for candidate in first.candidates] == [
        candidate.eig for candidate in second.candidates
    ]
