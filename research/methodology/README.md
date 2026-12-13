# Methodology Notes

Each major algorithm (simulation process, likelihood, posterior update, expected
information gain estimator, budget optimizer, comparison protocol) must have a
methodology note here before merge. Use `TEMPLATE.md`.

## Rules

- Explain the scientific reasoning, not just the code.
- State assumptions, limitations, and what would falsify the method.
- Keep model definitions and priors in sync with code and tests. Do not silently change
  them.
- Never present synthetic demonstrations as biological findings.

## Index

- Phase 1 (approved): `wright_fisher_baseline.md` — single-locus neutral drift baseline.
- Phase 2 (implemented, pending review): `selection_haploid.md` — single-locus haploid
  selection extension.
- Phase 3 (implemented, pending review): `mutation_haploid.md` — single-locus haploid
  two-allele forward/backward mutation extension.
- Phase 4 (implemented, pending review): `migration_haploid.md` — single-locus haploid
  migration/gene-flow extension with a fixed external source. Combined operators remain
  a separately validated future extension.
- Future (planned): `bayesian_inference.md` — competing hypotheses, priors, model
  comparison, identifiability diagnostics.
- Future (planned): `expected_information_gain.md` — EIG estimator, variance, and budget
  optimization.
