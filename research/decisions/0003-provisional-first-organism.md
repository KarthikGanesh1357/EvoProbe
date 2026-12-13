# ADR-0003: Provisional first organism and dataset suitability gate

- **Status:** accepted
- **Date:** 2026-12-08

## Context

Real-data integration needs a concrete organism, but committing before assessing public
data availability and sampling structure risks building against unsuitable data.

## Decision

- E. coli is the **provisional** first organism.
- No real dataset is integrated until its metadata, sampling structure, provenance,
  license, and suitability for hypothesis discrimination have been assessed and recorded.
- Synthetic datasets remain the primary controlled testbed regardless of organism choice.

## Consequences

- The real-data phase has an explicit assessment gate rather than an implicit assumption.
- E. coli choice may be revised if suitable public data is unavailable or unsuitable.
- Any data judged insufficient for identification must be labeled and reported as such.
