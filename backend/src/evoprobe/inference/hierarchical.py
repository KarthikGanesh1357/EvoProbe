"""Hierarchical comparison across replicate groups with shared parameters.

Each group (e.g. an LTEE population) is an independent replicate with its own latent
trajectory, but a model family and its parameterization are shared across groups. The
marginal likelihood of one parameterization is therefore the product of the per-group
likelihoods, i.e. the sum of their log likelihoods.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray

from evoprobe.data import Observation
from evoprobe.inference.comparison import (
    ModelComparisonResult,
    ParameterPosterior,
    family_log_evidence_from_likelihoods,
    finalize_comparison,
    normalize_prior,
)
from evoprobe.inference.filter import forward_filter
from evoprobe.models import (
    DEFAULT_GRIDS,
    HYPOTHESES,
    Hypothesis,
    ParameterGrid,
    ParameterSet,
    transition_matrix,
)


@dataclass(frozen=True, slots=True)
class GroupSeries:
    """One replicate's observations, in generation order, with its own initial state."""

    group: str
    observations: tuple[Observation, ...]
    initial_copies: int
    initial_generation: int = 0


def split_groups(
    observations: Sequence[Observation],
    *,
    initial_copies: int,
    initial_generation: int = 0,
    group_initial_states: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[GroupSeries, ...]:
    """Split an observation series by group, preserving first-seen group order.

    ``group_initial_states`` maps a group to ``(initial_copies, initial_generation)``
    and overrides the shared defaults for that group.
    """
    order: list[str] = []
    grouped: dict[str, list[Observation]] = {}
    for observation in observations:
        if observation.group not in grouped:
            order.append(observation.group)
            grouped[observation.group] = []
        grouped[observation.group].append(observation)
    overrides = group_initial_states or {}
    return tuple(
        GroupSeries(
            group=group,
            observations=tuple(grouped[group]),
            initial_copies=overrides.get(group, (initial_copies, initial_generation))[0],
            initial_generation=overrides.get(group, (initial_copies, initial_generation))[1],
        )
        for group in order
    )


def _grouped_log_likelihood(
    m: int,
    groups: Sequence[GroupSeries],
    hypothesis: Hypothesis,
    parameters: ParameterSet,
) -> float:
    matrix = transition_matrix(m, hypothesis, parameters)
    power_cache: dict[int, NDArray[np.float64]] = {}
    return sum(
        forward_filter(
            matrix,
            group.observations,
            group.initial_copies,
            initial_generation=group.initial_generation,
            power_cache=power_cache,
        ).log_likelihood
        for group in groups
    )


def compare_models_hierarchical(
    m: int,
    groups: Sequence[GroupSeries],
    *,
    family_prior: Mapping[Hypothesis, float] | None = None,
    grids: Mapping[Hypothesis, ParameterGrid] | None = None,
) -> ModelComparisonResult:
    """Compare families while sharing each parameterization across replicate groups.

    Each group uses its own initial state when supplied by ``split_groups``; otherwise
    the shared declared initial copy count and generation apply.
    """
    if not groups:
        raise ValueError("at least one group is required")
    active_grids = dict(DEFAULT_GRIDS if grids is None else grids)
    if set(active_grids) != set(HYPOTHESES):
        raise ValueError("grids must specify exactly the four candidate models")
    prior = normalize_prior(family_prior)
    log_evidence: dict[Hypothesis, float] = {}
    parameter_posteriors: dict[Hypothesis, tuple[ParameterPosterior, ...]] = {}
    for hypothesis in HYPOTHESES:
        evidence, entries = family_log_evidence_from_likelihoods(
            hypothesis,
            active_grids[hypothesis],
            partial(
                _grouped_log_likelihood,
                m,
                groups,
                hypothesis,
            ),
        )
        log_evidence[hypothesis] = evidence
        parameter_posteriors[hypothesis] = entries
    return finalize_comparison(log_evidence, parameter_posteriors, prior, active_grids)
