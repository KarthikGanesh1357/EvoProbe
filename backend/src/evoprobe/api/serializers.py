"""Conversion from domain results to transport schemas.

Shared by the HTTP API and the MCP tools so both surfaces report the same contracts.
"""

from __future__ import annotations

from evoprobe.api.schemas import (
    AnalysisResponse,
    BaselineResponse,
    CombinedAnalysisResponse,
    DatasetDetail,
    DatasetSummary,
    DiagnosticsResponse,
    FamilyComparisonResponse,
    ObservationResponse,
    ParameterPosteriorResponse,
    SamplingCandidateResponse,
    SamplingResponse,
)
from evoprobe.data import Baseline, DatasetRecord
from evoprobe.inference.analysis import CombinedDatasetAnalysis, DatasetAnalysis
from evoprobe.models import HYPOTHESES
from evoprobe.sampling import EIGResult


def baseline_response(value: Baseline) -> BaselineResponse:
    return BaselineResponse(
        generation=value.generation,
        focal_count=value.focal_count,
        sample_size=value.sample_size,
    )


def dataset_summary(record: DatasetRecord) -> DatasetSummary:
    metadata = record.metadata
    return DatasetSummary(
        dataset_id=metadata.dataset_id,
        name=metadata.name,
        description=metadata.description,
        provenance=metadata.provenance,
        organism=metadata.organism,
        ploidy=metadata.ploidy,
        population_size=metadata.population_size,
        allele_copy_count=metadata.allele_copy_count,
        initial_copies=metadata.initial_copies,
        group_count=len({observation.group for observation in record.observations}),
        observation_count=record.observation_count,
        first_generation=min(o.generation for o in record.observations),
        last_generation=max(o.generation for o in record.observations),
        generation_unit=metadata.generation_unit,
        candidate_generations=metadata.candidate_generations,
        source=metadata.source,
        license=metadata.license,
        version=metadata.version,
        access_date=metadata.access_date,
        has_ground_truth=record.ground_truth is not None,
    )


def dataset_detail(record: DatasetRecord) -> DatasetDetail:
    metadata = record.metadata
    return DatasetDetail(
        **dataset_summary(record).model_dump(),
        baseline=baseline_response(metadata.baseline) if metadata.baseline else None,
        group_baselines={
            group: baseline_response(baseline)
            for group, baseline in metadata.group_baselines.items()
        },
        notes=list(metadata.notes),
        observations=[
            ObservationResponse(
                generation=observation.generation,
                focal_count=observation.focal_count,
                sample_size=observation.sample_size,
                group=observation.group,
            )
            for observation in record.observations
        ],
    )


def diagnostics_response(analysis: DatasetAnalysis) -> DiagnosticsResponse:
    diagnostics = analysis.diagnostics
    return DiagnosticsResponse(
        entropy_nats=diagnostics.entropy_nats,
        effective_models=diagnostics.effective_models,
        max_posterior=diagnostics.max_posterior,
        max_posterior_hypothesis=diagnostics.max_posterior_hypothesis,
        runner_up_hypothesis=diagnostics.runner_up_hypothesis,
        top_two_margin=diagnostics.top_two_margin,
        top_two_log_bayes_factor=diagnostics.top_two_log_bayes_factor,
        prior_sensitivity={
            hypothesis.value: value
            for hypothesis, value in diagnostics.prior_sensitivity.items()
        },
        warnings=list(diagnostics.warnings),
    )


def analysis_response(analysis: DatasetAnalysis) -> AnalysisResponse:
    comparison = analysis.comparison
    return AnalysisResponse(
        dataset_id=analysis.dataset_id,
        provenance=analysis.provenance,
        model_version=analysis.model_version,
        code_version=analysis.code_version,
        seed=analysis.seed,
        organism=analysis.organism,
        ploidy=analysis.ploidy,
        population_size=analysis.population_size,
        allele_copy_count=analysis.allele_copy_count,
        initial_copies=analysis.initial_copies,
        initial_generation=analysis.initial_generation,
        parameter_scale=analysis.parameter_scale,
        groups=analysis.groups,
        family_prior={
            hypothesis.value: weight
            for hypothesis, weight in comparison.family_prior.items()
        },
        log_marginal=comparison.log_marginal,
        comparison=[
            FamilyComparisonResponse(
                hypothesis=hypothesis,
                log_evidence=comparison.log_evidence[hypothesis],
                posterior=comparison.posterior[hypothesis],
                parameter_posteriors=[
                    ParameterPosteriorResponse(
                        parameters=list(entry.parameters),
                        log_evidence=entry.log_evidence,
                        posterior=entry.posterior,
                    )
                    for entry in comparison.parameter_posteriors[hypothesis]
                ],
            )
            for hypothesis in HYPOTHESES
        ],
        diagnostics=diagnostics_response(analysis),
        warnings=list(analysis.warnings),
    )


def combined_response(analysis: CombinedDatasetAnalysis) -> CombinedAnalysisResponse:
    combined = analysis.combined
    parameters = combined.max_posterior_parameters
    return CombinedAnalysisResponse(
        dataset_id=analysis.dataset_id,
        provenance=analysis.provenance,
        model_version=analysis.model_version,
        code_version=analysis.code_version,
        seed=analysis.seed,
        allele_copy_count=analysis.allele_copy_count,
        groups=analysis.groups,
        mechanism_probabilities=dict(combined.mechanism_probabilities),
        all_off_posterior=combined.all_off_posterior,
        entropy_nats=combined.entropy_nats,
        effective_parameterizations=combined.effective_parameterizations,
        max_posterior=combined.max_posterior,
        max_posterior_parameters={
            "selection_coefficient": parameters.selection_coefficient,
            "forward_mutation_rate": parameters.forward_mutation_rate,
            "backward_mutation_rate": parameters.backward_mutation_rate,
            "migration_rate": parameters.migration_rate,
            "source_frequency": parameters.source_frequency,
        },
        warnings=list(analysis.warnings),
    )


def sampling_response(record: DatasetRecord, result: EIGResult) -> SamplingResponse:
    warnings: list[str] = []
    if result.tied_generations:
        warnings.append("candidate times are tied within the tie tolerance")
    if result.near_tied_generations:
        warnings.append("candidate times are within the near-tie tolerance")
    return SamplingResponse(
        dataset_id=record.dataset_id,
        recommended_generation=result.recommended_generation,
        sample_size=result.sample_size,
        candidates=[
            SamplingCandidateResponse(generation=candidate.generation, eig=candidate.eig)
            for candidate in result.candidates
        ],
        tied_generations=list(result.tied_generations),
        near_tied_generations=list(result.near_tied_generations),
        tie_tolerance=result.tie_tolerance,
        near_tie_tolerance=result.near_tie_tolerance,
        warnings=warnings,
    )
