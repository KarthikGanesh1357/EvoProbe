"""Typed API request and response contracts for the reformed backend."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from evoprobe.core.provenance import Provenance
from evoprobe.models import Hypothesis, ParameterScale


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


class BaselineResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation: int = Field(ge=0)
    focal_count: int = Field(ge=0)
    sample_size: int = Field(gt=0)


class ObservationResponse(BaselineResponse):
    group: str = Field(default="all", min_length=1)


class DatasetSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str
    description: str = ""
    provenance: Provenance
    organism: str
    ploidy: str
    population_size: int
    allele_copy_count: int
    initial_copies: int | None
    group_count: int
    observation_count: int
    first_generation: int
    last_generation: int
    generation_unit: str
    candidate_generations: list[int]
    source: str = ""
    license: str = ""
    version: str = ""
    access_date: str = ""
    has_ground_truth: bool = False


class DatasetDetail(DatasetSummary):
    baseline: BaselineResponse | None = None
    group_baselines: dict[str, BaselineResponse] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    observations: list[ObservationResponse] = Field(default_factory=list)


class ParameterPosteriorResponse(BaseModel):
    parameters: list[float]
    log_evidence: float
    posterior: float


class FamilyComparisonResponse(BaseModel):
    hypothesis: Hypothesis
    log_evidence: float
    posterior: float
    parameter_posteriors: list[ParameterPosteriorResponse]


class DiagnosticsResponse(BaseModel):
    entropy_nats: float
    effective_models: float
    max_posterior: float
    max_posterior_hypothesis: Hypothesis
    runner_up_hypothesis: Hypothesis
    top_two_margin: float
    top_two_log_bayes_factor: float
    prior_sensitivity: dict[str, float]
    warnings: list[str]


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    family_prior: dict[Hypothesis, float] | None = None
    scale: ParameterScale = ParameterScale.raw
    allele_copy_count: int | None = Field(default=None, ge=1, le=1000)


class AnalysisResponse(BaseModel):
    dataset_id: str
    provenance: Provenance
    model_version: str
    code_version: str
    seed: int | None
    organism: str
    ploidy: str
    population_size: int
    allele_copy_count: int
    initial_copies: int
    initial_generation: int
    parameter_scale: str
    groups: int
    family_prior: dict[str, float]
    log_marginal: float
    comparison: list[FamilyComparisonResponse]
    diagnostics: DiagnosticsResponse
    warnings: list[str]


class SamplingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    sample_size: int | None = Field(default=None, ge=1, le=1_000_000)


class SamplingCandidateResponse(BaseModel):
    generation: int
    eig: float


class SamplingResponse(BaseModel):
    dataset_id: str
    recommended_generation: int
    sample_size: int
    candidates: list[SamplingCandidateResponse]
    tied_generations: list[int]
    near_tied_generations: list[int]
    tie_tolerance: float
    near_tie_tolerance: float
    warnings: list[str]


class CombinedAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    allele_copy_count: int | None = Field(default=None, ge=1, le=1000)


class CombinedAnalysisResponse(BaseModel):
    dataset_id: str
    provenance: Provenance
    model_version: str
    code_version: str
    seed: int | None
    allele_copy_count: int
    groups: int
    mechanism_probabilities: dict[str, float]
    all_off_posterior: float
    entropy_nats: float
    effective_parameterizations: float
    max_posterior: float
    max_posterior_parameters: dict[str, float]
    warnings: list[str]


class CreateAgentSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, max_length=200)


class AgentToolCallResponse(BaseModel):
    call_id: str
    name: str
    arguments: str
    result: str
    ok: bool


class AgentMessageResponse(BaseModel):
    message_id: str
    role: str
    content: str
    tool_calls: list[AgentToolCallResponse]
    created_at: str


class AgentSessionResponse(BaseModel):
    session_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class AgentSessionDetail(AgentSessionResponse):
    messages: list[AgentMessageResponse]


class SendAgentMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=20000)
