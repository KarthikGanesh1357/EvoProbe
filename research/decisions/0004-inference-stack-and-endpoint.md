# ADR-0004: Bayesian inference stack and primary endpoint

- **Status:** accepted
- **Date:** 2026-12-08

## Context

The platform must compare four evolutionary hypotheses with uncertainty-aware inference
and an explicit objective for adaptive sampling.

## Decision

- Use **PyMC** for Bayesian inference (MCMC with diagnostics; approximate methods only if
  clearly labeled).
- Prioritize **evolutionary hypothesis discrimination** as the primary endpoint, measured
  by expected information gain over the hypothesis space.
- Report full posteriors or credible intervals plus identifiability diagnostics; never a
  single-number verdict.
- Establish analytic validation cases before implementing complex sampling.

## Consequences

- PyMC and ArviZ are introduced behind the `inference` optional dependency in Phase 2,
  keeping Phase 0/1 installs light.
- Expected information gain targets the hypothesis posterior, which aligns simulation,
  inference, and adaptive sampling around one objective.
- Identifiability safeguards are mandatory because discrimination may be weak or
  impossible for some datasets.
