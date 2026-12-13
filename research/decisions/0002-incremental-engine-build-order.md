# ADR-0002: Incremental simulation build order

- **Status:** accepted
- **Date:** 2026-12-08

## Context

Adding mutation, selection, and migration simultaneously makes it hard to attribute bugs
and impossible to validate each mechanism against known results. Genetic drift is the
simplest stochastic baseline.

## Decision

Build the engine incrementally:

1. Single-locus Wright-Fisher **drift** baseline, validated against analytic results.
2. **Selection** as a separately tested extension.
3. **Mutation** as a separately tested extension.
4. **Migration** as a separately tested extension.

Drift remains the baseline process. The four mechanisms are not assumed to be mutually
exclusive in biological reality; later phases support mixtures and model averaging.

## Consequences

- Each extension has its own methodology note, tests, and validation case before the next
  is added.
- Analytic checks (e.g. drift variance, fixation probabilities, deterministic selection)
  anchor correctness early.
- Slower feature breadth, much higher confidence in correctness.
