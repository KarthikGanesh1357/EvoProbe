
"""Typed API request and response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evoprobe.core.provenance import Provenance, RunMetadata
from evoprobe.inference.hmm import Hypothesis


class HealthResponse(BaseModel):
    status: str
    version: str


class MetaResponse(BaseModel):
    """Metadata describing the current build and the provenance labels it supports."""

    version: str
    phase: str
    scientific_ready: bool
    provenance_labels: list[Provenance]
    capabilities: list[str]


class MapState(BaseModel):
    """A mapping of parameter values to posterior probabilities."""

    model_config = ConfigDict(extra="forbid")

    values: list[float] = Field(default_factory=list)
    probabilities: list[float] = Field(default_factory=list)


class ParameterEstimates(BaseModel):
    """Parameter estimates with marginal posterior maps for each evolutionary mechanism."""

    model_config = ConfigDict(extra="forbid")

    selection_coefficient: MapState
    forward_mutation_rate: MapState
    backward_mutation_rate: MapState
    migration_rate: MapState
    source_frequency: MapState


class DatasetRecord(BaseModel):
    """A dataset record returned by the dataset API endpoints."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str = Field(default="")
    description: str = Field(default="")
    provenance: Provenance
    organism: str = "Escherichia coli"
    ploidy: str = "haploid"
    population_size: int = Field(default=50, ge=1, le=100)
    allele_copy_count: int = Field(default=50, ge=1, le=100)
    initial_copies: int | None = Field(default=None, ge=0)
    generation_unit: str = "generation"
    candidate_generations: list[int] = Field(
        default_factory=list,
        max_length=8,
    )
    observation_count: int = Field(default=0, ge=0)
    first_generation: int = Field(default=0, ge=0)
    last_generation: int = Field(default=0, ge=0)
    source: str = ""
    license: str = ""
    version: str = ""
    access_date: str = ""
    notes: list[str] = Field(default_factory=list)


class DemoAnalyzeRequest(BaseModel):
    """Interactive synthetic-demo inputs with conservative performance bounds."""

    model_config = ConfigDict(extra="forbid")

    generating_hypothesis: Hypothesis = Hypothesis.selection
    population_size: int = Field(default=50, ge=1, le=100)
    initial_copies: int = Field(default=10, ge=0)
    generations: int = Field(default=60, ge=1, le=120)
    seed: int = Field(default=0, ge=0)
    selection_coefficient: float = Field(default=0.02, gt=-1.0)
    mutation_forward_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    mutation_backward_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    migration_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    source_frequency: float = Field(default=0.5, ge=0.0, le=1.0)
    observation_generations: list[int] = Field(
        default_factory=lambda: [5, 10, 15, 20, 25, 30, 35, 40],
        max_length=25,
    )
    sample_size: int = Field(default=25, ge=1, le=100)
    candidate_generations: list[int] = Field(
        default_factory=lambda: [45, 50, 55, 60],
        max_length=8,
    )
    future_sample_size: int | None = Field(default=None, ge=1, le=100)


class TrajectoryPoint(BaseModel):
    generation: int
    focal_copies: int
    focal_frequency: float


class ObservationRecord(BaseModel):
    generation: int
    focal_count: int
    sample_size: int
    observed_frequency: float


class ModelComparisonEntry(BaseModel):
    hypothesis: Hypothesis
    log_evidence: float
    posterior: float


class ParameterGrids(BaseModel):
    selection: list[float]
    mutation: list[list[float]]
    migration: list[list[float]]
    drift: list[float]
    model_family_prior: dict[str, float]
    within_family_prior: str


class EIGCandidateResponse(BaseModel):
    generation: int
    eig: float
    tied_for_maximum: bool
    near_tied_for_maximum: bool


class RecommendationResponse(BaseModel):
    generation: int
    eig: float
    tied_for_maximum: bool
    near_tied_for_maximum: bool
    note: str


class EIGTolerances(BaseModel):
    tie_tolerance: float
    near_tie_tolerance: float
    numerical_note: str


class DemoAnalyzeResponse(BaseModel):
    provenance: Provenance
    run_metadata: RunMetadata
    input: DemoAnalyzeRequest
    generating_model: Hypothesis
    generating_parameters: dict[str, float]
    latent_trajectory: list[TrajectoryPoint]
    observations: list[ObservationRecord]
    model_comparison: list[ModelComparisonEntry]
    parameter_grids: ParameterGrids
    eig_candidates: list[EIGCandidateResponse]
    recommendation: RecommendationResponse
    eig_tolerances: EIGTolerances
    warnings: list[str]
    assumptions: list[str]


class DatasetAnalysisRequest(BaseModel):
    """Request for dataset-backed combined mechanism analysis."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    candidate_generations: list[int] | None = Field(
        default=None,
        max_length=8,
        description="Candidate future sampling generations",
    )
    future_sample_size: int | None = Field(
        default=None,
        ge=1,
        description="Number of individuals to sample at candidate generations",
    )


class DatasetAnalysisResponse(BaseModel):
    """Response from dataset-backed combined mechanism analysis."""

    model_config = ConfigDict(extra="forbid")

    provenance: Provenance
    run_metadata: RunMetadata
    dataset_id: str
    dataset_name: str
    generating_model: Hypothesis
    generating_parameters: dict[str, float]
    latent_trajectory: list[TrajectoryPoint]
    observations: list[ObservationRecord]
    model_comparison: list[ModelComparisonEntry]
    mechanism_probabilities: dict[str, float]
    parameter_estimates: ParameterEstimates
    posterior_summary: dict[str, float]
    parameter_summaries: list[dict[str, object]]
    eig_candidates: list[EIGCandidateResponse]
    recommendation: RecommendationResponse
    eig_tolerances: EIGTolerances
    warnings: list[str]
    assumptions: list[str]
    input: dict[str, Any] = Field(
        default_factory=lambda: {
            "future_sample_size": None,
            "generations": [],
            "sample_size": 0,
            "candidate_generations": [],
        },
        description="Input parameters for the analysis run.",
    )
