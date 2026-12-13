# Phase 1 Combined-Model Validation Results

- **Date:** 2026-12-10
- **Model version:** `combined_mechanism-0.1`
- **Provenance:** `synthetic`
- **Status:** exact results from one primary pre-registered run, plus a clearly labelled
  post-hoc prior-sensitivity run
- **Manifest:** `phase1_combined_manifest.md`
- **Machine-readable outputs:** `phase1_combined_results.json`,
  `phase1_combined_results_hierarchical_prior.json`

These are synthetic method-validation results. They are not empirical biological findings.
No scenario, grid, threshold, or result was removed.

## Run Commands

Primary equal-parameterization prior:

```bash
cd backend
PYTHONPATH=src .venv/Scripts/python.exe -m evoprobe.validation.combined_validation \
  > ../research/validation/phase1_combined_results.json
```

Post-hoc mechanism-activation prior sensitivity (`p = 0.5` per process):

```bash
cd backend
PYTHONPATH=src .venv/Scripts/python.exe -m evoprobe.validation.combined_validation \
  --prior hierarchical \
  > ../research/validation/phase1_combined_results_hierarchical_prior.json
```

All scenarios used seeds `11, 12, 13`, `M = 40`, observations at generations
`5,10,15,20,25,30,35,40,45`, sample size `25`, and a generation-0 baseline sample of size
`25`.

## Primary Results: Equal Prior Over 125 Parameterizations

| Scenario | Joint recovery | 90% interval coverage | False positives | False negatives | Max posterior | Effective params | True-signature posterior |
|----------|----------------|-----------------------|-----------------|-----------------|---------------|------------------|--------------------------|
| `mutation_drift` | 0.0109 | 6/6 | migration 3/3; selection 3/3 | mutation 0/3 | 0.0311 | 75.10 | 0.0291 |
| `standing_selection` | 0.0663 | 3/3 | migration 1/3; mutation 3/3 | selection 0/3 | 0.1134 | 27.06 | 0.2447 |
| `mutation_migration_drift` | 0.0153 | 12/12 | selection 3/3 | migration 0/3; mutation 0/3 | 0.0636 | 51.18 | 0.1350 |
| `all_components` | 0.0230 | 15/15 | none | migration 0/3; mutation 0/3; selection 0/3 | 0.0394 | 53.70 | 0.5354 |
| `drift_only` | 0.0371 | n/a | migration 2/3; mutation 3/3; selection 3/3 | none | 0.0581 | 49.83 | 0.0371 |
| `mutation_only` | 0.0182 | 6/6 | migration 3/3; selection 3/3 | mutation 0/3 | 0.0253 | 74.90 | 0.0474 |
| `migration_only` | 0.0253 | 6/6 | mutation 3/3; selection 3/3 | migration 0/3 | 0.0672 | 48.63 | 0.0403 |
| `selection_only` | 0.0069 | 3/3 | migration 3/3; mutation 3/3 | selection 0/3 | 0.0433 | 69.27 | 0.0169 |
| `confounded_selection_mutation` | 0.0312 | 3/3 | migration 2/3; mutation 3/3 | selection 0/3 | 0.0555 | 57.07 | 0.1422 |

Aggregate counts:

- False-positive activations: **44/48**.
- False-negative activations: **0/33**.
- Active-parameter credible-interval coverage: **54/54**.
- The confounded scenario's pre-registered mutation-only explanation reached mean
  posterior **0.0688**, versus **0.1422** for the true selection-only explanation. The
  noiseless trajectory maximum absolute difference was **0.0348**.

### Nearest Marginal Mass

Mean posterior mass on the nearest grid value for each truly active parameter:

| Scenario | Nearest marginal mass |
|----------|-----------------------|
| `mutation_drift` | backward mutation 0.2631; forward mutation 0.2631 |
| `standing_selection` | selection 0.1907 |
| `mutation_migration_drift` | backward mutation 0.3273; forward mutation 0.4819; migration 0.5115; source frequency 0.9102 |
| `all_components` | backward mutation 0.3854; forward mutation 0.4612; migration 0.4615; selection 0.2630; source frequency 0.8879 |
| `mutation_only` | backward mutation 0.2728; forward mutation 0.2728 |
| `migration_only` | migration 0.5208; source frequency 0.8649 |
| `selection_only` | selection 0.2333 |
| `confounded_selection_mutation` | selection 0.2116 |

## Interpretation

1. **The implementation behaves deterministically and remains normalized.** Posterior and
   coverage metrics are well formed. The compact credible intervals are conservative: all
   54 active-parameter intervals covered the truth.
2. **Every truly active mechanism was detected at the activity threshold.** Across 33
   active-process checks, none fell below posterior activity `0.5`.
3. **Activation false positives are high and are largely prior-induced.** The equal prior
   over 125 parameterizations assigns prior activity probability `100/125 = 0.8` to each of
   mutation, migration, and selection, because each process is active in 100 grid points.
   Therefore the primary run does **not** establish calibrated mechanism-activation
   inference. The observed 44/48 false-positive activations are consistent with this prior
   artifact.
4. **Joint parameter recovery is weak.** Mean joint posterior on the nearest combined
   parameterization ranges from `0.0069` to `0.0663`, while nearest marginal masses range
   from about `0.19` to `0.91`. The data often retain broad uncertainty across combined
   parameterizations.
5. **The all-components scenario is the most discriminative signature case.** Its true
   activation signature reached mean posterior `0.5354`, but joint parameter recovery
   remained `0.0230`.
6. **The confounded selection/mutation scenario is not resolved cleanly.** The true
   selection-only signature had more mass than the mutation-only explanation, but the
   mutation process still crossed the activity threshold in all three seeds. This is a
   confounded result, not a decisive identification.
7. **Coverage must not be read as precision.** All intervals covered because posterior
   uncertainty was broad. High coverage alone is insufficient evidence of a calibrated,
   useful inference.

## Post-Hoc Prior-Sensitivity Analysis

The mechanism-activation prior assigns independent activation probability `0.5` to
mutation, migration, and selection and spreads mass equally within each activation pattern.
It was run **after** the primary analysis and is not a replacement for the pre-registered
primary result.

| Scenario | Joint recovery | 90% interval coverage | False positives | False negatives | Max posterior | Effective params | True-signature posterior |
|----------|----------------|-----------------------|-----------------|-----------------|---------------|------------------|--------------------------|
| `mutation_drift` | 0.0533 | 6/6 | migration 3/3; selection 2/3 | mutation 0/3 | 0.0839 | 56.89 | 0.1417 |
| `standing_selection` | 0.0750 | 3/3 | migration 1/3; mutation 1/3 | selection 1/3 | 0.2894 | 20.75 | 0.2802 |
| `mutation_migration_drift` | 0.0196 | 12/12 | selection 1/3 | migration 0/3; mutation 2/3 | 0.1306 | 39.68 | 0.1713 |
| `all_components` | 0.0078 | 15/15 | none | migration 0/3; mutation 1/3; selection 2/3 | 0.1436 | 38.69 | 0.1678 |
| `drift_only` | 0.2060 | n/a | migration 0/3; mutation 1/3; selection 2/3 | none | 0.2067 | 31.57 | 0.2060 |
| `mutation_only` | 0.0746 | 6/6 | migration 2/3; selection 0/3 | mutation 0/3 | 0.0856 | 51.75 | 0.1929 |
| `migration_only` | 0.1235 | 6/6 | mutation 1/3; selection 2/3 | migration 0/3 | 0.1425 | 36.57 | 0.1885 |
| `selection_only` | 0.0293 | 3/3 | migration 3/3; mutation 2/3 | selection 1/3 | 0.0908 | 52.53 | 0.0747 |
| `confounded_selection_mutation` | 0.0455 | 3/3 | migration 0/3; mutation 2/3 | selection 2/3 | 0.1975 | 35.50 | 0.1933 |

Aggregate sensitivity counts: false-positive activations **23/48**, false-negative
activations **9/33**, active-parameter interval coverage **54/54**. The activation prior
therefore trades false positives for false negatives. It does not fix identifiability: the
data and design remain insufficient for calibrated activation claims.

## Exit Assessment

The combined kernel, shared operators, combined inference, standing-variation initial
state, combined EIG, API units, and validation harness are implemented and covered by
tests. The primary validation run does **not** support a claim of calibrated
mechanism-activation inference or precise joint-parameter recovery.

Phase 2 should not claim empirical mechanism discovery. Before such claims, the design
should be revised and re-pre-registered with, for example, more informative observation
schedules, larger populations/samples, longer windows, hierarchical prior calibration, and
an explicit activation-calibration criterion. This document preserves the unfavorable
results rather than tuning them away.
