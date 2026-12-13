# Phase 1b Prior Calibration Results

- **Status:** calibration executed; no candidate prior eligible; held-out not executed
- **Provenance:** synthetic
- **Model:** `combined_mechanism-0.1`, unchanged kernel and fixed 125-point inference grid
- **Protocol lock:** `phase1b_protocol_lock.json` (`status: calibrated_no_candidate`)
- **Scenario manifest SHA-256:** `3f63874b5f7f497e7bdd88a723c2e504afde5a5fce946255f3e61fbd42ad25ad`
- **Calibration results SHA-256:** `fe791dae877b11dad049304554bcf7f4e28e43c192727fd71a2d88a6d3732975`

This is a synthetic method-validation result. It is not evidence about any real
bacterial population or outbreak.

## 1. What Was Run

The pre-registered calibration stage was executed exactly as locked: 74 scenarios and
1,850 replicates (60 main-factorial scenarios with 1,500 replicates; 14 confounded
scenarios with 350 replicates). All six candidate/reference priors were evaluated on the
same simulated replicates. The held-out stage remains locked and unexecuted because
calibration selected no eligible prior.

The implementation also passed pre-calibration checks: prior weights sum to one, all
weights are positive, activation probabilities and active-count distributions match the
candidate definitions, and a fixed-seed prior-predictive simulation check completed.
See `phase1b_prior_predictive_checks.json`.

## 2. Decision

**No calibration candidate met the pre-registered eligibility thresholds.** Therefore:

1. no Phase 1b prior is adopted;
2. the held-out set was not used to rescue a candidate;
3. activation inference remains implemented but must be labelled experimental and
   uncalibrated in the application and documentation;
4. the existing model and grid are retained unchanged.

The negative result is itself informative: sparse activation priors suppress active-
mechanism calls enough that mutation and selection are effectively undetectable at the
pre-registered 0.5 activation threshold in this scenario matrix.

## 3. Main-Factorial Calibration Metrics

`P` = precision, `R` = recall, `FPR` = false-positive rate. Values in brackets are 95%
Clopper-Pearson intervals for rate metrics. `Coverage` is the pooled 90% credible-interval
coverage of active parameters. `Eligible` applies the full pre-registered threshold set,
including FNR and interval lower/upper bounds.

| Prior | Mutation P / R / FPR | Migration P / R / FPR | Selection P / R / FPR | Coverage | Eligible |
|-------|----------------------|-----------------------|-----------------------|----------|----------|
| R0 reference | 0.533 / 1.000 / 1.000 | 0.600 / 0.990 / 0.754 | 0.533 / 1.000 / 1.000 | 0.996 | no (not eligible by design) |
| R1 reference | 0.656 / 0.861 / 0.517 | 0.661 / 0.865 / 0.507 | 0.597 / 0.424 / 0.327 | 0.992 | no (not eligible by design) |
| C1 | 0.854 / 0.044 / 0.009 | 0.785 / 0.529 / 0.166 | undefined / 0.000 / 0.000 | 0.967 | no |
| C2 | 0.785 / 0.128 / 0.040 | 0.751 / 0.642 / 0.243 | undefined / 0.000 / 0.000 | 0.979 | no |
| C3 | 0.883 / 0.066 / 0.010 | 0.777 / 0.554 / 0.181 | undefined / 0.000 / 0.000 | 0.969 | no |
| C4 | 0.886 / 0.049 / 0.007 | 0.768 / 0.555 / 0.191 | undefined / 0.000 / 0.000 | 0.953 | no |

`undefined` precision means the candidate made zero selection-active calls, so precision
has no denominator. Selection recall is zero for C1-C4.

### Why each candidate failed

- **C1-C4** all fail mutation recall/FNR and selection recall/FNR thresholds.
- C1-C4 also fail migration FPR and sometimes migration precision/FNR thresholds.
- C3 and C4 pass the coverage threshold but fail the classification-safety thresholds.
- R0 and R1 are reference priors only. R0 shows the known active-call artifact; R1 improves
  recall but retains very high false-positive rates, especially for mutation and selection.
- No candidate has both acceptable recall and acceptable false-positive control across all
  three mechanisms.

## 4. Identifiability and Confounding

The confounded calibration scenarios show why activation is not reliably identifiable in
this design. Examples from C3 (the simplest hierarchical candidate):

| Scenario | Truth | Mean true-signature posterior | Mean confounder-signature posterior |
|----------|-------|-------------------------------|-------------------------------------|
| weak selection vs drift (`n=10`) | selection `s=+0.01` | 0.112 | 0.565 (drift) |
| weak selection vs drift (`n=30`) | selection `s=+0.01` | 0.118 | 0.583 (drift) |
| negative selection vs drift (`n=10`) | selection `s=-0.03` | 0.145 | 0.723 (drift) |
| negative selection vs drift (`n=30`) | selection `s=-0.03` | 0.129 | 0.646 (drift) |
| mutation vs migration (`n=10`) | mutation | 0.201 | 0.213 (migration) |
| mutation vs migration (`n=30`) | mutation | 0.146 | 0.179 (migration) |
| selection vs migration (`n=30`) | selection | 0.116 | 0.066 (migration) |
| standing variation vs mutation (`n=30`) | drift with standing variation | 0.617 | 0.074 (mutation) |

These are descriptive synthetic results. They show that weak selection is frequently
better explained by drift alone, and mutation versus migration can be nearly symmetric.
They also show that standing variation can be recovered more strongly when the initial
state is genuinely broad. The system must not claim all four mechanisms are identifiable.

## 5. Consequence for the Application

The application must:

- display activation results as **experimental / uncalibrated**;
- report the negative Phase 1b outcome and the prior that was actually used;
- show posterior uncertainty, credible intervals, and identifiability diagnostics;
- avoid presenting mechanism activation as a validated classification;
- continue to support the end-to-end scientific workflow and fixed-versus-adaptive
  sampling comparison without claiming calibration that was not achieved.

## 6. Reproducibility Artifacts

- `phase1b_scenario_manifest.json`: generated scenario and seed manifest.
- `phase1b_seed_manifest.json`: per-scenario seed lists.
- `phase1b_prior_predictive_checks.json`: pre-calibration prior checks.
- `phase1b_protocol_lock.json`: frozen hashes and lifecycle status.
- `phase1b_calibration_results.json`: all calibration aggregates and 1,850 replicate records.
- `phase1b_selection.json`: eligibility checks and the `none_eligible` decision.
- `phase1b_heldout_results.json`: not created; held-out remains locked and unexecuted.

No held-out result exists, by design.
