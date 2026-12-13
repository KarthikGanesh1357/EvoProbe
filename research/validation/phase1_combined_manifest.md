# Phase 1 Combined-Model Validation Manifest (Pre-Registered)

- **Status:** pre-registered before running Phase 1 validation
- **Model version:** `combined_mechanism-0.1`
- **Provenance:** `synthetic`
- **Purpose:** method validation only; not biological evidence

## Scope

These scenarios test the unified combined-mechanism foundation. They do not validate real
data, clinical use, or outbreak response. Results are reported with exact seeds and
parameters and are not presented as empirical findings.

## Fixed configuration

Unless a scenario overrides it:

- population size `M = N = 40` (haploid);
- observation generations `5, 10, 15, 20, 25, 30, 35, 40, 45`;
- sample size `25` at every observation;
- one baseline sample of size `25` at generation `0` used to construct the initial-state
  Beta-Binomial prior (`alpha = beta = 1`);
- combined inference grid: selection `{-0.03, -0.01, 0, 0.01, 0.03}`, mutation
  `{(0,0), (0.01,0.01), (0.02,0.02), (0.01,0), (0,0.01)}`, migration
  `{(0,0), (0.05,0.2), (0.05,0.8), (0.1,0.2), (0.1,0.8)}` with `q` canonicalized to
  `0` when `m = 0`;
- equal prior over unique combined parameterizations;
- seeds `11, 12, 13` per scenario;
- all data generated with named RNG streams and recorded seeds.

## Scenarios

| Name | True generating parameters | Initial state | Mechanisms expected active | Purpose |
|------|----------------------------|---------------|----------------------------|---------|
| `mutation_drift` | `s=0, u=0.02, v=0.02, m=0` | fixed `p0=0.2` | mutation, drift | Detect recurrent mutation against drift |
| `standing_selection` | `s=0.03, u=0, v=0, m=0` | Beta-Binomial mean `0.3`, concentration `20` | standing variation, selection, drift | Selection on pre-existing polymorphism |
| `mutation_migration_drift` | `s=0, u=0.01, v=0.01, m=0.1, q=0.8` | fixed `p0=0.2` | mutation, migration, drift | Coexisting mutation and migration |
| `all_components` | `s=0.03, u=0.01, v=0.01, m=0.1, q=0.8` | Beta-Binomial mean `0.3`, concentration `20` | standing variation, mutation, migration, selection, drift | Represent all conceptual components together |
| `drift_only` | `s=0, u=0, v=0, m=0` | fixed `p0=0.2` | drift | All process mechanisms disabled |
| `mutation_only` | `s=0, u=0.02, v=0.02, m=0` | fixed `p0=0.2` | mutation, drift | Selection and migration disabled |
| `migration_only` | `s=0, u=0, v=0, m=0.1, q=0.8` | fixed `p0=0.2` | migration, drift | Mutation and selection disabled |
| `selection_only` | `s=0.03, u=0, v=0, m=0` | fixed `p0=0.2` | selection, drift | Mutation and migration disabled |
| `confounded_selection_mutation` | `s=0.03, u=0, v=0, m=0` | fixed `p0=0.2` | selection (true), drift | Mutation-only `u=0.01, v=0` is expected to produce a similar rise; compare posterior mass and identifiability |

The "expected active" labels are simulation ground truth, not inference inputs. Drift is
always present in the finite-population kernel. Standing variation is an initial-state
condition, not a process-activation parameter.

## Pre-registered evaluation criteria

For each scenario and seed, report:

1. **Posterior normalization:** all parameterization posteriors sum to `1 ± 1e-12`.
2. **Parameter recovery:** posterior mass on the nearest grid parameterization to the true
   active parameter values, and posterior mass within one grid step of each true active
   parameter marginal. No point-estimate-only claim.
3. **Uncertainty calibration:** equal-tailed 90% credible intervals from the discrete
   marginal posterior for active `s`, `u`, `v`, `m` and `q`; report whether the true value is
   contained. Aggregate coverage is descriptive and reported with the number of intervals.
4. **False positives:** for each process expected inactive, report whether posterior
   activity probability is `>= 0.5`.
5. **False negatives:** for each process expected active, report whether posterior activity
   probability is `>= 0.5`.
6. **Identifiability:** maximum parameterization posterior, posterior entropy, effective
   number of parameterizations `exp(entropy)`, and initial-state polymorphism probability.
   These are reported as diagnostics, not converted into an overconfident binary verdict.
7. **Confounding:** for the pre-registered confounded scenario, report posterior mass on
   parameterizations matching the selection-only and mutation-only explanations, plus the
   maximum absolute difference between their noiseless expected frequency trajectories.

## Reporting rules

- Report all scenarios and seeds, including unfavorable or null results.
- Never present synthetic scenario results as empirical biological findings.
- Do not tune grids, priors, scenarios or thresholds after seeing results without recording
  the change and re-running.
- Preserve exact output tables or JSON from the validation run.

## Results

- Exact primary results and a labelled post-hoc prior-sensitivity analysis:
  `phase1_combined_results.md`.
- Raw JSON: `phase1_combined_results.json` and
  `phase1_combined_results_hierarchical_prior.json`.
- The primary run's high activation false-positive rate is reported as a limitation, not
  tuned away. The post-hoc prior-sensitivity run is not the pre-registered primary result.
