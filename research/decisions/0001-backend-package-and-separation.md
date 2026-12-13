# ADR-0001: Backend package layout and science/presentation separation

- **Status:** accepted
- **Date:** 2026-12-08

## Context

EvoProbe combines a Python scientific engine with a React frontend. If scientific
quantities are recomputed in the frontend, results can silently diverge from the backend
and violate reproducibility and integrity rules.

## Decision

- The scientific engine is a single importable Python package, `backend/src/evoprobe/`,
  with subpackages `core`, `simulation`, `inference`, `adaptive_sampling`, and `api`.
  This is an idiomatic `src` layout mapping onto the conceptual folders in `AGENTS.md`.
- The frontend is presentation-only. It may format, sort, filter, and visualize values
  from typed API responses, but it must not compute likelihoods, posteriors, expected
  information gain, or optimization results.

## Consequences

- Scientific logic is unit-testable in isolation and reusable from scripts.
- The API layer becomes the single contract boundary; it must return provenance,
  uncertainty, seed, and model version.
- Frontend work can proceed independently using contract stubs, but cannot be the source
  of any scientific number.
