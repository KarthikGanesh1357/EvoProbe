# Phase 1b Pre-Registration: Mechanism-Activation Prior Calibration

- **Registration status:** proposed for review; not executed
- **Date proposed:** 2026-12-10
- **Model:** `combined_mechanism-0.1`, unchanged
- **Provenance:** `synthetic`
- **Registration scope:** calibrate and validate a prior over the existing 125-point
  combined-mechanism grid
- **Not in scope:** Phase 2, kernel changes, grid changes, real data, empirical mechanism
  discovery, clinical or surveillance claims

## 1. Background and Diagnosis

Phase 1 established that the combined kernel and inference machinery are implemented and
deterministic, but mechanism-activation inference is not calibrated:

- equal-parameter prior: `0/33` false negatives and `44/48` false positives;
- post-hoc independent activation prior with `p=0.5`: `9/33` false negatives and `23/48`
  false positives.

The equal-parameter prior is not equal over mechanism hypotheses. Because the grid contains
`4^k` parameterizations for an activation pattern with `k` active processes, an equal prior
over 125 parameterizations induces

```text
pi(z) = 4^k / 125 = 0.8^k * 0.2^(3-k).
```

This is an independent Bernoulli(0.8) prior. Each mechanism has prior activation probability
`0.8`; drift-only has prior probability `0.008`; all-three-active has prior probability
`0.512`. At the `0.5` activation threshold, the prior already favors "active" before data.
The post-hoc `p=0.5` prior removes that specific bias but sits on the decision boundary and
has no sparsity or within-active value structure.

The Phase 1 results are preserved as diagnostics. They are not used to choose a candidate
prior in this registration.

## 2. Research Question

Among a pre-specified set of prior structures on the existing combined grid, which one
produces the best-calibrated mechanism-activation decisions across a balanced synthetic
calibration suite without unacceptable credible-interval coverage loss, and does it remain
calibrated on a locked held-out suite?

This is a calibration question, not an estimate of real-world mechanism prevalence. The
synthetic design prevalence is fixed by the scenario matrix.

## 3. Hypotheses

Directional expectations, not significance-test hypotheses:

- `R0` will reproduce the prior-induced false-positive pattern.
- `R1` will trade false positives for false negatives because its prior activation equals
  the decision threshold.
- Sparse or hierarchical candidates (`C1`-`C4`) will be better calibrated than `R0`/`R1` on
  the balanced calibration suite if the prior artifact is the dominant problem.
- Confounded scenarios may remain non-identifiable even if activation calibration improves.
  Improving activation calibration does not imply that all mechanisms are identifiable.

No p-values will be computed for these expectations. The selection rule in Section 8 is
based on estimation with uncertainty intervals.

## 4. Candidate Priors

Full assumptions are in `phase1b_candidate_priors.md`.

Eligible candidates:

- `C1`: independent activation with fixed `p0=0.25`, uniform within activation pattern.
- `C2`: number active `K ~ TruncatedPoisson(1)`, uniform over patterns with the same `K`,
  uniform within pattern.
- `C3`: hierarchical `p ~ Beta(1,3)` with independent Bernoulli activation conditional on
  `p`, uniform within pattern.
- `C4`: `C3` activation plus within-active value priors: equiprobable mutation-direction
  classes, symmetric selection, symmetric source frequency.

Reference-only priors:

- `R0`: current equal-parameterization prior.
- `R1`: Phase 1 post-hoc independent `p=0.5` prior.

Deferred and ineligible:

- `C5`: mechanism-specific elicited prior. No numeric values until a separate elicitation
  protocol exists.

The candidate set and hyperparameters are fixed before calibration. They are not selected
from Phase 1 outcomes.

## 5. Design

The exact scenario matrix is in `phase1b_scenario_matrix.md`.

### 5.1 Calibration suite

Balanced factorial:

- activation patterns: `000,100,010,001,110,101,011,111`;
- weak and strong non-null effects; one null strength;
- initial states: fixed `p0=0.20` and Beta(6,14);
- sample sizes `n=10,30`;
- `M=40`, generations `0..50`, observations at `5,10,15,20,25,30,35,40,45`;
- baseline sample `n0=25`;
- 25 seeds per scenario;
- 60 scenarios, 1500 replicates.

Confounded suite:

- seven scenarios: selection/migration, selection/mutation, mutation/migration,
  standing/mutation, weak selection/drift, weak migration/drift, negative selection/drift;
- both sample sizes;
- 25 seeds per scenario;
- 350 replicates.

Calibration data alone determine prior eligibility and ranking.

### 5.2 Held-out suite

Balanced factorial with different values:

- same eight patterns;
- initial states: fixed `p0=0.35` and Beta(2,6);
- sample sizes `n=15,40`;
- `M=60`, generations `0..55`, observations at
  `4,9,14,19,24,29,34,39,44,49`;
- baseline sample `n0=30`;
- off-grid weak/strong truths;
- 30 seeds per scenario;
- 60 scenarios, 1800 replicates.

Held-out confounded suite:

- same seven confounder types with different values;
- both held-out sample sizes;
- 30 seeds per scenario;
- 420 replicates.

Held-out scenarios are fixed and hashed before calibration, and are not executed until the
prior is frozen.

### 5.3 Generative-model consistency

The kernel is unchanged. All scenarios use the same combined operator order:

```text
mutation -> migration -> selection -> drift
```

Standing variation remains an initial-state condition. Drift remains the final binomial
resampling step. No candidate prior changes the likelihood, grid, transition matrix, or
simulation code.

## 6. Primary Endpoints

Primary endpoints are computed per mechanism on the balanced calibration factorial.

For each mechanism `m`:

- precision;
- recall;
- false-positive rate;
- false-negative rate;
- 90% credible-interval coverage for active mechanism parameters.

Definitions and formulas are in
`phase1b_prior_calibration_protocol.md`, Section 6.

The decision threshold is fixed at posterior activation `0.5`.

## 7. Secondary Endpoints

Per mechanism:

- Brier score;
- log loss;
- expected calibration error with five bins;
- AUROC;
- maximum posterior, entropy, effective parameterizations, and true-signature posterior.

Confounded scenarios:

- true-signature posterior;
- pre-registered confounder-signature posterior;
- noiseless trajectory separation;
- whether the true signature posterior exceeds the confounder signature posterior.

Coverage for inactive mechanisms is reported as neutral-value containment, not as a primary
activation metric.

## 8. Analysis and Selection Rule

### 8.1 Uncertainty intervals

- Clopper-Pearson 95% intervals for recall, false-positive rate, false-negative rate, and
  coverage.
- Stratified nonparametric bootstrap, 10,000 replicates, bootstrap seed `20261212`, for
  precision, Brier score, log loss, ECE, and AUROC.
- No p-values and no multiplicity-adjusted significance claims.

### 8.2 Eligibility

A candidate is eligible only if, for every mechanism on the calibration balanced factorial:

- precision point estimate `>= 0.70` and lower 95% bootstrap bound `>= 0.60`;
- recall point estimate `>= 0.85` and lower 95% Clopper-Pearson bound `>= 0.75`;
- false-positive-rate point estimate `<= 0.15` and upper 95% bound `<= 0.25`;
- false-negative-rate point estimate `<= 0.15` and upper 95% bound `<= 0.25`;
- coverage point estimate `>= 0.85` and lower 95% bound `>= 0.80`.

These thresholds are fixed research-screening tolerances, not clinical criteria. If no
candidate is eligible, no prior is adopted.

### 8.3 Ranking

Among eligible candidates:

1. lowest maximum per-mechanism Brier score;
2. if top candidates differ by less than `0.01` and their bootstrap intervals overlap,
   lowest maximum per-mechanism log loss;
3. then lowest maximum ECE;
4. then structurally simpler prior in the order `C1 < C2 < C3 < C4`.

The selected prior is frozen and hashed.

### 8.4 Held-out validation

The frozen prior is evaluated once on the held-out balanced factorial using the same
eligibility criteria. Held-out confounded scenarios are reported as stress tests and are not
used to search for a different prior.

If held-out eligibility fails, the registered conclusion is: **no calibrated prior adopted
in Phase 1b**. Phase 1 remains a research prototype. Held-out data are not reused for
tuning.

## 9. Replicate Counts and Seeds

- Calibration root seed: `20261210`.
- Held-out root seed: `20261211`.
- Replicate seed:
  `derive_seed(root, "phase1b", split, scenario_id, replicate_index)`.
- Calibration replicate indices: `0..24`.
- Held-out replicate indices: `0..29`.
- No global RNG state.
- Target worst-case 95% binomial half-width `<= 0.05`; planned positive/negative trials
  exceed the required `385` per denominator.
- No sequential stopping and no optional stopping.

## 10. Data Inclusion and Exclusions

- All pre-registered scenarios are included.
- No scenario is excluded because its result is unfavorable.
- A replicate may be repeated only for a documented technical failure, using the same seed.
- Outcome-based seed replacement or scenario deletion is prohibited.
- Any deviation is recorded in the amendment log.
- Synthetic provenance is attached to every result.

## 11. Reproducibility and Locking

Before running calibration:

1. generate the scenario manifest from `phase1b_scenario_matrix.md`;
2. generate the seed list using the registered derivation;
3. hash the protocol, candidate specifications, scenario manifest, seed list, and analysis
   code with SHA-256;
4. record the hashes in the amendment/lock log;
5. confirm that the held-out suite has not been executed.

Proposed lock fields:

```text
protocol_sha256: PENDING-AT-LOCK
candidate_priors_sha256: PENDING-AT-LOCK
scenario_manifest_sha256: PENDING-AT-LOCK
seed_manifest_sha256: PENDING-AT-LOCK
analysis_code_commit: PENDING-AT-LOCK
```

These are placeholders, not fabricated hashes. They must be filled only when the files are
actually frozen.

Every result records:

- model version and code version;
- dependency versions;
- scenario ID, split, seed, and derived seed;
- true parameters and initial state;
- candidate prior ID and weight hash;
- posterior, metrics, and interval method.

## 12. Interpretation Rules

- A prior may be described only as "calibrated on the Phase 1b synthetic suite" if it passes
  both calibration and held-out criteria.
- It must not be described as a real-world mechanism prevalence prior.
- Improved activation precision does not establish that all mechanisms are identifiable.
- Confounded scenarios may legitimately remain non-identifiable.
- Null and unfavorable results are reported, not hidden.
- No real biological, clinical, or policy claim follows from this experiment.
- No Phase 2 work begins from a successful Phase 1b calibration.

## 13. Deviations and Amendments

Any change after the lock must be recorded with:

- date and reason;
- affected files and hashes;
- whether calibration or held-out data had been inspected;
- whether the change is a technical fix or a scientific amendment;
- whether calibration must restart;
- confirmation that held-out remained unexecuted.

Scientific amendments after calibration outcomes are known require a new registration and a
new held-out suite. The original results remain reported.

## 14. Registration Approval

This document is a proposal for review. No candidate prior is implemented, no calibration
scenario is executed, and no held-out scenario is unsealed until the design is approved.

Approval fields:

```text
reviewer:
date:
approved_protocol_sha256:
notes:
```
