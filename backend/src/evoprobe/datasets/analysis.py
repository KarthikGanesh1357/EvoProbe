"""Dataset-backed combined-mechanism analysis.

The analysis is deterministic for a given dataset and configuration. It uses the frozen
combined kernel and grid. Because Phase 1b found no eligible activation prior, the only
available prior is uniform and all activation output is labelled experimental/uncalibrated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from evoprobe import __version__
from evoprobe.adaptive_sampling.combined_eig import (
    CombinedEIGCandidate,
    CombinedEIGResult,
    combined_expected_information_gain,
)
from evoprobe.core.provenance import Provenance, RunMetadata
from evoprobe.core.validation import require_integer
from evoprobe.datasets.registry import (
    MAX_CANDIDATE_HORIZON,
    MAX_CANDIDATES,
    DatasetRecord,
)
from evoprobe.inference.combined import (
    CombinedInferenceResult,
    CombinedParameterization,
    combined_model_evidence,
)
from evoprobe.inference.hmm import ObservationSeries
from evoprobe.simulation.initial_state import (
    InitialStateSummary,
    initial_state_from_observation,
    initial_state_summary,
    point_mass_initial_state,
)
from evoprobe.simulation.wright_fisher import WrightFisherConfig

MODEL_VERSION = "dataset-combined-uncalibrated-1"
CALIBRATION_STATUS = "calibrated_no_candidate"
CALIBRATION_NOTE = (
    "Phase 1b prior calibration found no eligible activation-prior candidate. "
    "No prior was adopted and held-out validation was not run. Activation inference "
    "is therefore experimental and uncalibrated."
)
PARAMETER_NAMES = (
    "selection_coefficient",
    "forward_mutation_rate",
    "backward_mutation_rate",
    "migration_rate",
    "source_frequency",
)

SCIENTIFIC_ASSUMPTIONS: tuple[str, ...] = (
    "The population is haploid with M = population_size; population_size is the "
    "analysis-window allele-copy count, not census size.",
    "Mutation, migration and selection are independently switchable mechanisms "
    "inside one combined kernel. Genetic drift is always present in the "
    "finite-population Wright-Fisher kernel. "
    "mutually exclusive biological causes.",
    "Mechanism probabilities are marginal activation probabilities, not probabilities "
    "that a mechanism is the sole cause.",
    "Observations are treated as binomial samples from a latent resistance-allele frequency.",
    "The inference grid and combined kernel are fixed; only a uniform prior over the "
    "combined grid is used because no calibrated activation prior was adopted.",
    "Posterior probabilities are conditional on the dataset metadata, observation model, "
    "fixed grid, and prior.",
    "Results are research outputs, not clinical or surveillance-policy guidance.",
)


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """User-selectable analysis settings that do not change the scientific model."""

    candidate_generations: tuple[int, ...] | None = None
    future_sample_size: int | None = None
    prior: Literal["uniform"] = "uniform"


@dataclass(frozen=True, slots=True)
class ParameterSummary:
    parameter: str
    values: tuple[float, ...]
    probabilities: tuple[float, ...]
    mean: float
    median: float
    lower_95: float
    upper_95: float
    map_value: float
    map_probability: float
    zero_probability: float


@dataclass(frozen=True, slots=True)
class ActivationPatternSummary:
    mutation_active: bool
    migration_active: bool
    selection_active: bool
    probability: float
    label: str


@dataclass(frozen=True, slots=True)
class PosteriorSummary:
    max_posterior: float
    posterior_entropy: float
    effective_parameterizations: float
    all_off_posterior: float
    top_parameterization: CombinedParameterization
    top_parameterization_posterior: float
    top_activation_pattern: ActivationPatternSummary


@dataclass(frozen=True, slots=True)
class DatasetAnalysis:
    record: DatasetRecord
    config: AnalysisConfig
    initial_state: InitialStateSummary
    inference: CombinedInferenceResult
    posterior_summary: PosteriorSummary
    parameter_summaries: tuple[ParameterSummary, ...]
    eig: CombinedEIGResult
    future_sample_size: int
    warnings: tuple[str, ...]
    assumptions: tuple[str, ...] = SCIENTIFIC_ASSUMPTIONS
    run_metadata: RunMetadata = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "run_metadata",
            RunMetadata(
                provenance=self.record.provenance,
                seed=self.record.seed,
                model_version=MODEL_VERSION,
                code_version=__version__,
                config={
                    "dataset_id": self.record.dataset_id,
                    "dataset_provenance": self.record.provenance.value,
                    "observations_sha256": self.record.observations_sha256,
                    "population_size": self.record.population_size,
                    "allele_copy_count": self.record.allele_copy_count,
                    "initial_state": {
                        "mean_frequency": self.initial_state.mean_frequency,
                        "variance": self.initial_state.variance,
                        "boundary_probability": self.initial_state.boundary_probability,
                    },
                    "candidate_generations": [
                        candidate.generation for candidate in self.eig.candidates
                    ],
                    "future_sample_size": self.future_sample_size,
                    "prior": self.config.prior,
                    "calibration_status": CALIBRATION_STATUS,
                    "model_version": MODEL_VERSION,
                },
            ),
        )


def _weighted_quantile(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    probability: float,
) -> float:
    order = np.argsort(values)
    sorted_values = values[order]
    sorted_weights = weights[order]
    cumulative = np.cumsum(sorted_weights)
    index = int(np.searchsorted(cumulative, probability, side="left"))
    index = min(index, len(sorted_values) - 1)
    return float(sorted_values[index])


def _parameter_summary(inference: CombinedInferenceResult, name: str) -> ParameterSummary:
    marginal = inference.marginal(name)
    items = sorted(marginal.items())
    values = np.array([value for value, _ in items], dtype=np.float64)
    probabilities = np.array([probability for _, probability in items], dtype=np.float64)
    total = float(probabilities.sum())
    if total <= 0.0:
        raise DatasetAnalysisError(f"parameter marginal {name} has zero mass")
    probabilities = probabilities / total
    mean = float(np.dot(values, probabilities))
    median = _weighted_quantile(values, probabilities, 0.5)
    lower = _weighted_quantile(values, probabilities, 0.025)
    upper = _weighted_quantile(values, probabilities, 0.975)
    map_index = int(np.argmax(probabilities))
    zero_probability = float(probabilities[np.isclose(values, 0.0)].sum())
    return ParameterSummary(
        parameter=name,
        values=tuple(float(value) for value in values),
        probabilities=tuple(float(value) for value in probabilities),
        mean=mean,
        median=median,
        lower_95=lower,
        upper_95=upper,
        map_value=float(values[map_index]),
        map_probability=float(probabilities[map_index]),
        zero_probability=zero_probability,
    )


def _signature_label(
    mutation_active: bool,
    migration_active: bool,
    selection_active: bool,
) -> str:
    active = [
        name
        for name, flag in (
            ("mutation", mutation_active),
            ("migration", migration_active),
            ("selection", selection_active),
        )
        if flag
    ]
    return "all inactive" if not active else "+".join(active)


def _posterior_summary(inference: CombinedInferenceResult) -> PosteriorSummary:
    pattern_mass: dict[tuple[bool, bool, bool], float] = {}
    for parameterization, probability in inference.posterior.items():
        signature = (
            parameterization.mutation_active,
            parameterization.migration_active,
            parameterization.selection_active,
        )
        pattern_mass[signature] = pattern_mass.get(signature, 0.0) + probability
    top_signature, top_signature_probability = max(
        pattern_mass.items(), key=lambda item: (item[1], item[0])
    )
    top_parameterization, top_probability = max(
        inference.posterior.items(), key=lambda item: (item[1], item[0])
    )
    return PosteriorSummary(
        max_posterior=inference.max_posterior,
        posterior_entropy=inference.posterior_entropy,
        effective_parameterizations=inference.effective_parameterizations,
        all_off_posterior=inference.all_off_posterior,
        top_parameterization=top_parameterization,
        top_parameterization_posterior=top_probability,
        top_activation_pattern=ActivationPatternSummary(
            mutation_active=top_signature[0],
            migration_active=top_signature[1],
            selection_active=top_signature[2],
            probability=top_signature_probability,
            label=_signature_label(*top_signature),
        ),
    )


def _initial_state(
    record: DatasetRecord,
) -> tuple[NDArray[np.float64], InitialStateSummary]:
    m = record.allele_copy_count
    if record.baseline_focal_count is not None and record.baseline_sample_size is not None:
        probabilities = initial_state_from_observation(
            record.baseline_focal_count,
            record.baseline_sample_size,
            m,
        )
    elif record.initial_copies is not None:
        probabilities = point_mass_initial_state(m, record.initial_copies)
    else:
        raise DatasetAnalysisError("dataset has neither baseline sample nor initial_copies")
    return probabilities, initial_state_summary(probabilities, m)


def _analysis_warnings(
    record: DatasetRecord,
    inference: CombinedInferenceResult,
    initial_state: InitialStateSummary,
    eig: CombinedEIGResult,
) -> tuple[str, ...]:
    warnings = [CALIBRATION_NOTE]
    if record.provenance is Provenance.real:
        warnings.append(
            "Real dataset: results are conditional on the metadata-declared effective "
            "population size, baseline, and sampling model; they are not biological validation."
        )
    elif record.provenance is Provenance.synthetic:
        warnings.append(
            "Synthetic dataset demonstration: these results are methodology output, "
            "not biological evidence."
        )
    else:
        warnings.append(
            "Mixed-provenance dataset: synthetic and real components must be interpreted "
            "separately and are not interchangeable evidence."
        )
    if inference.max_posterior < 0.6:
        warnings.append(
            "Posterior support is spread across multiple parameterizations; mechanisms "
            "may be confounded and should not be interpreted as identified."
        )
    if inference.all_off_posterior > 0.2:
        warnings.append(
            "The all-inactive (pure drift/standing) parameterization retains substantial "
            "posterior mass."
        )
    if initial_state.boundary_probability > 0.5:
        warnings.append(
            "The initial-state distribution places most mass at a frequency boundary, "
            "which can make mechanisms weakly identifiable."
        )
    if len(record.observations) < 3:
        warnings.append(
            "Fewer than three post-baseline observations are available; information about "
            "mechanism activation is limited."
        )
    if record.baseline_focal_count is None:
        warnings.append(
            "Initial allele-copy count is treated as a known point mass; initial-state "
            "uncertainty is not represented for this dataset."
        )
    if any(candidate.eig < 0.0 for candidate in eig.candidates):
        warnings.append(
            "One or more EIG estimates are negative due to finite-precision Monte Carlo/"
            "floating-point error; values are reported unclamped."
        )
    tied = [candidate.generation for candidate in eig.candidates if candidate.tied_for_maximum]
    if len(tied) > 1:
        warnings.append(
            "Multiple candidate times are tied within the documented EIG tolerance; the "
            "first is recommended deterministically."
        )
    near_tied = [
        candidate.generation
        for candidate in eig.candidates
        if candidate.near_tied_for_maximum
    ]
    if near_tied:
        warnings.append(
            "One or more candidate times are near-tied with the maximum EIG; the "
            "recommendation is not decisive."
        )
    if not math.isfinite(inference.max_posterior):
        warnings.append("Posterior probabilities are not finite.")
    return tuple(warnings)


class DatasetAnalysisError(ValueError):
    """Dataset analysis inputs are inconsistent or unsupported."""


def _resolve_candidates(
    record: DatasetRecord,
    config: AnalysisConfig,
) -> tuple[int, ...]:
    values = config.candidate_generations or record.candidate_generations
    if not values:
        raise DatasetAnalysisError("at least one candidate generation is required")
    if len(values) > MAX_CANDIDATES:
        raise DatasetAnalysisError(f"at most {MAX_CANDIDATES} candidate generations are allowed")
    converted = tuple(require_integer(value, "candidate_generation") for value in values)
    if len(set(converted)) != len(converted):
        raise DatasetAnalysisError("candidate generations must be unique")
    if list(converted) != sorted(converted):
        raise DatasetAnalysisError("candidate generations must be strictly increasing")
    if converted[0] <= record.last_generation:
        raise DatasetAnalysisError(
            "candidate generations must be strictly after the final observation"
        )
    if converted[-1] > record.last_generation + MAX_CANDIDATE_HORIZON:
        raise DatasetAnalysisError(
            f"candidate generations must be within {MAX_CANDIDATE_HORIZON} "
            f"{record.generation_unit}s of the final observation"
        )
    return converted


def _resolve_future_sample_size(
    record: DatasetRecord,
    config: AnalysisConfig,
) -> int:
    default = min(
        record.allele_copy_count,
        max(1, record.observations[-1].sample_size),
    )
    value = (
        default
        if config.future_sample_size is None
        else require_integer(config.future_sample_size, "future_sample_size")
    )
    if value <= 0 or value > record.allele_copy_count:
        raise DatasetAnalysisError(
            "future_sample_size must be between 1 and the dataset allele-copy count"
        )
    return value


def analyze_dataset(
    record: DatasetRecord,
    config: AnalysisConfig | None = None,
) -> DatasetAnalysis:
    """Run combined inference and EIG for a validated dataset."""
    if not isinstance(record, DatasetRecord):
        raise TypeError("record must be a DatasetRecord")
    analysis_config = config or AnalysisConfig()
    if analysis_config.prior != "uniform":
        raise DatasetAnalysisError(
            "only the uniform prior is available while activation inference is uncalibrated"
        )
    candidates = _resolve_candidates(record, analysis_config)
    future_sample_size = _resolve_future_sample_size(record, analysis_config)
    baseline = WrightFisherConfig.haploid(record.population_size)
    initial_probabilities, initial_summary = _initial_state(record)
    if record.initial_copies is None:
        raise DatasetAnalysisError("dataset initial copy count is unavailable")
    series = ObservationSeries(
        initial_copies=record.initial_copies,
        observations=record.observations,
    )
    inference = combined_model_evidence(
        baseline,
        series,
        initial_probabilities,
        prior=None,
        initial_generation=0,
    )
    eig = combined_expected_information_gain(
        baseline,
        series,
        initial_probabilities,
        inference,
        candidates,
        future_sample_size,
        initial_generation=0,
    )
    return DatasetAnalysis(
        record=record,
        config=analysis_config,
        initial_state=initial_summary,
        inference=inference,
        posterior_summary=_posterior_summary(inference),
        parameter_summaries=tuple(
            _parameter_summary(inference, name) for name in PARAMETER_NAMES
        ),
        eig=eig,
        future_sample_size=future_sample_size,
        warnings=_analysis_warnings(record, inference, initial_summary, eig),
    )


def recommendation_candidate(eig: CombinedEIGResult) -> CombinedEIGCandidate:
    """Return the deterministic recommended EIG candidate."""
    for candidate in eig.candidates:
        if candidate.generation == eig.recommended_generation:
            return candidate
    raise DatasetAnalysisError("EIG recommendation is not in the candidate list")


__all__ = [
    "AnalysisConfig",
    "ActivationPatternSummary",
    "CALIBRATION_NOTE",
    "CALIBRATION_STATUS",
    "DatasetAnalysis",
    "DatasetAnalysisError",
    "MODEL_VERSION",
    "PARAMETER_NAMES",
    "ParameterSummary",
    "PosteriorSummary",
    "SCIENTIFIC_ASSUMPTIONS",
    "analyze_dataset",
    "recommendation_candidate",
]
