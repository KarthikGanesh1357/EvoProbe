# Phase 1b Prior-Calibration Protocol

- **Status:** proposed for review only; no prior implemented, no calibration run started
- **Model version:** `combined_mechanism-0.1`
- **Provenance:** synthetic
- **Scope:** prior calibration for mechanism activation only
- **Explicitly out of scope:** Phase 2, model changes, kernel changes, grid changes,
  real-data ingestion, frontend work, and claims of empirical mechanism discovery

## 1. Audit of the Existing Implementation

The current combined model is a haploid, discrete-generation kernel with fixed operator
order:

```text
mutation -> migration -> selection -> drift
```

Drift is the final binomial resampling step. Standing variation is represented by an
initial-state distribution; it is not a transition operator. The same
`combined_post_operator_frequency` and `combined_transition_matrix` functions are used by
simulation, inference, and EIG. The existing Phase 1b design preserves this contract.

The inference foundation:

1. evaluates the fixed 125-point parameter grid;
2. computes a forward-filter likelihood for every parameterization;
3. normalizes posterior weights;
4. reports activation probability for mutation, migration, and selection;
5. reports all-off posterior, entropy, effective parameterizations, maximum posterior,
   and initial-state diagnostics.

The current validation harness defines activation at a posterior threshold of `0.5`. It
counts false positives for truly inactive mechanisms and false negatives for truly active
mechanisms. Phase 1 used only three seeds per scenario, so the reported counts are coarse.

The existing Phase 1 results are preserved unchanged:

- equal-parameter prior: `0/33` false negatives, `44/48` false positives;
- post-hoc mechanism-activation prior with `p=0.5`: `9/33` false negatives, `23/48` false
  positives;
- all reported 90% active-parameter intervals covered the truth, but intervals were broad.

## 2. Precise Cause of the False-Positive Activations

### 2.1 The equal prior is not equal over mechanism hypotheses

The grid has 125 unique parameterizations. For an activation pattern `z` with `k` active
processes, the number of grid points is `4^k`:

| Pattern | Grid points |
|---------|-------------|
| none active | 1 |
| one active | 4 each |
| two active | 16 each |
| all three active | 64 |
| total | 125 |

An equal prior over parameterizations assigns `pi(theta) = 1/125`. The induced prior over
activation patterns is therefore

```text
pi(z) = 4^k / 125 = 0.8^k * 0.2^(3-k).
```

This is exactly an independent Bernoulli(0.8) prior for the three mechanisms. It is not a
uniform prior over the eight mechanism hypotheses.

Consequences:

- prior activation probability for each mechanism: `0.8`;
- prior probability of drift-only: `0.008`;
- prior probability of all three active: `0.512`;
- prior odds active:inactive per mechanism: `4:1`;
- the all-active pattern is 64 times more probable than the drift-only pattern.

At the `0.5` activation threshold, the prior already classifies every mechanism as active
before observing data. The posterior activation probability is a sum over all grid points
where the mechanism is active. Even if active parameterizations have somewhat lower average
likelihood, the 4:1 prior odds and the many active grid points keep substantial mass on
"active" under short, noisy series. This explains why Phase 1 had no false negatives but
many false positives: the prior strongly favors complex active models.

### 2.2 The post-hoc `p=0.5` prior is not a calibrated fix

The post-hoc prior fixes the prior activation probability at `0.5` by assigning equal mass
to the eight activation patterns and uniform mass within each pattern. This removes the
0.8 artifact, but:

- the decision threshold is also `0.5`, so the prior sits exactly on the boundary;
- the eight patterns include equally weighted 0-, 1-, 2-, and 3-active explanations;
- it still has no sparsity preference and no within-active value prior.

Weak data therefore move posterior activation either side of `0.5`, producing both false
positives and false negatives. The observed Phase 1 trade-off (`23/48` false positives and
`9/33` false negatives) is consistent with this. It is not evidence that `p=0.5` is the
right prior.

### 2.3 Activation labels and dynamic neutrality

Migration is defined as active when `m > 0`. If the source frequency equals the current
focal frequency (`q = p`), the migration operator is dynamically neutral even though the
parameterization is labeled migration-active. Some Phase 1 migration grid points used
`q=0.2` with a fixed initial `p0=0.2`; those points are effectively drift-only. This is not
the main cause of the prior artifact, but it is a real identifiability ambiguity. The
calibration design uses source frequencies far from the initial state in the main
factorial, and near-neutral source frequencies only in explicitly labelled stress
scenarios.

### 2.4 Short series and coarse grids amplify the problem

The Phase 1 data had `M=40`, nine observations, and three seeds per scenario. The fixed grid
is coarse. Many active and inactive parameterizations can produce similar trajectories.
When likelihood differences are small, prior mass dominates. The new design increases the
number of scenarios and seeds and separates weak from strong effects, but it does not claim
that any prior can make fundamentally uninformative scenarios identifiable.

## 3. Calibration Question

The experiment asks:

> Among a pre-specified set of prior structures over the existing combined grid, which
> prior yields the best-calibrated mechanism-activation decisions across a balanced
> synthetic calibration suite, without sacrificing credible-interval coverage, and does it
> remain calibrated on a locked held-out suite?

It does **not** ask which prior best reproduces a real-world prevalence. The synthetic
design prevalence is artificial. Precision and false-positive rates are therefore reported
with the scenario design explicitly attached.

The experiment does **not** permit:

- changing the kernel, operator order, likelihood, grid, or initial-state model;
- selecting a prior from the Phase 1 outcomes;
- inspecting held-out outcomes before freezing the prior;
- tuning against held-out scenarios;
- presenting synthetic calibration as biological evidence.

## 4. Candidate Priors

The full specifications and assumptions are in `phase1b_candidate_priors.md`.

Reference priors:

- `R0`: current equal-parameterization prior; diagnostic only, not eligible.
- `R1`: post-hoc independent `p=0.5` prior; continuity reference, not eligible.

Eligible candidates:

- `C1`: fixed sparse independent activation, `p0=0.25`.
- `C2`: truncated-Poisson number of active mechanisms, `lambda=1`.
- `C3`: hierarchical Beta-Bernoulli activation, `p ~ Beta(1,3)`.
- `C4`: `C3` activation plus within-active value priors, including equal mutation-direction
  classes.

Deferred:

- `C5`: mechanism-specific elicited prior. No numeric values are proposed until a separate
  expert-elicitation protocol exists.

The candidate set is fixed before calibration. Candidate hyperparameters are based on
explicit structural assumptions, not on the Phase 1 false-positive/false-negative counts.
Phase 1 is used only to diagnose the defect in `R0` and to justify why the experiment is
needed.

## 5. Experiment Design Summary

The exact scenario matrix is in `phase1b_scenario_matrix.md`.

### 5.1 Calibration suite

- Balanced main factorial:
  - 8 activation patterns;
  - weak and strong effects (null pattern has one strength);
  - fixed and Beta-Binomial initial states;
  - sample sizes `n=10,30`;
  - `M=40`, generations `0..50`, observations at `5,10,15,20,25,30,35,40,45`;
  - 25 seeds per scenario;
  - 60 scenarios, 1500 replicates.
- Seven confounded scenarios at both sample sizes:
  - selection versus migration;
  - selection versus mutation;
  - mutation versus migration;
  - standing variation versus mutation;
  - weak selection versus drift;
  - weak migration versus drift;
  - negative selection versus drift;
  - 25 seeds per scenario, 350 replicates.

Calibration replicates are used only to evaluate and select candidate priors.

### 5.2 Held-out suite

- Same eight-pattern factorial but different:
  - `M=60`;
  - observation schedule `4,9,14,19,24,29,34,39,44,49`;
  - fixed `p0=0.35` and Beta(2,6) initial state;
  - sample sizes `n=15,40`;
  - off-grid weak/strong strengths;
  - 30 seeds per scenario;
  - 60 scenarios, 1800 replicates.
- Seven held-out confounded scenarios at both sample sizes, 30 seeds each, 420 replicates.

Held-out scenarios are frozen and not executed until the prior is selected.

### 5.3 Generative-model consistency

Every scenario uses the existing combined simulator and the unchanged inference kernel.
Before calibration:

1. verify the one-step combined matrix equals the standalone matrix for each single-mechanism
   parameterization;
2. verify combined likelihood for a single active mechanism equals the standalone filter
   likelihood;
3. verify the same operator order is used in simulation and inference;
4. verify EIG prediction uses the same kernel;
5. verify no candidate prior modifies the likelihood or transition probabilities.

Any failure is a technical stop, not a calibration result.

## 6. Primary Endpoints

All primary endpoints are computed **per mechanism** (`mutation`, `migration`, `selection`)
on the balanced calibration factorial. Confounded scenarios are analyzed separately.

For replicate `r` and mechanism `m`:

- true activation `A_{m,r} in {0,1}`;
- posterior activation `P_{m,r} in [0,1]`;
- decision `D_{m,r} = 1[P_{m,r} >= 0.5]`.

Confusion counts:

```text
TP_m = sum_r A_{m,r} D_{m,r}
FP_m = sum_r (1 - A_{m,r}) D_{m,r}
TN_m = sum_r (1 - A_{m,r}) (1 - D_{m,r})
FN_m = sum_r A_{m,r} (1 - D_{m,r})
```

### 6.1 Required metrics per mechanism

1. **Precision**
   ```text
   TP_m / (TP_m + FP_m)
   ```
   Undefined if there are no positive calls; such a candidate is ineligible.
2. **Recall**
   ```text
   TP_m / (TP_m + FN_m)
   ```
3. **False-positive rate**
   ```text
   FP_m / (FP_m + TN_m)
   ```
4. **False-negative rate**
   ```text
   FN_m / (TP_m + FN_m)
   ```
5. **Credible-interval coverage**
   - For active mechanism `m`, a replicate is covered when every truly active parameter for
     that mechanism is inside its 90% equal-tailed discrete marginal credible interval:
     - mutation: `u` and `v`;
     - migration: `m` and `q`;
     - selection: `s`.
   - Report per-parameter coverage as well as the all-active-parameters coverage.
   - For inactive mechanisms, report neutral-value containment separately for `u`, `v`,
     `m`, and `s` where defined. This is a diagnostic, not a substitute for activation
     precision.

### 6.2 Secondary metrics per mechanism

- Brier score: `mean_r (P_{m,r} - A_{m,r})^2`.
- Log loss with probabilities clipped to `[1e-6, 1-1e-6]`.
- Expected calibration error (ECE) with five equal-width probability bins:
  - report bin counts and observed-active fraction per bin;
  - do not use ECE alone for selection.
- AUROC for activation probability.
- Identifiability diagnostics: maximum posterior, entropy, effective parameterizations,
  true-signature posterior.

### 6.3 Confounded-scenario endpoints

For each confounded scenario and mechanism:

- posterior activation probability;
- posterior mass on the true activation signature;
- posterior mass on the pre-registered confounder signature;
- maximum absolute difference between the true and confounder noiseless expected
  trajectories;
- whether the true signature posterior exceeds the confounder signature posterior.

These are descriptive. A prior is not allowed to claim identification merely because a
point estimate favors the truth. If the true and confounder posteriors overlap, the result is
reported as non-identifiable.

## 7. Uncertainty Intervals

All intervals are 95% unless stated otherwise. No p-values are used.

### 7.1 Rates with fixed denominators

For recall, false-positive rate, false-negative rate, and coverage, use exact
Clopper-Pearson intervals on the relevant denominator:

- recall/FNR: `TP+FN` positive trials;
- FPR: `FP+TN` negative trials;
- coverage: number of active-mechanism replicates.

This is conservative and pre-registered.

### 7.2 Precision and proper scores

Precision has a random denominator `TP+FP`. Use a stratified nonparametric bootstrap:

- strata: scenario identifiers;
- resample replicates with replacement within each scenario, preserving each scenario's
  replicate count;
- pool the resampled replicates and recompute precision, Brier score, log loss, ECE, and
  AUROC;
- 10,000 bootstrap replicates;
- bootstrap seed `20261212`;
- report the 2.5th and 97.5th percentiles;
- if a bootstrap replicate has an undefined precision, discard it and report the number of
  undefined replicates. With the planned counts this should be negligible.

### 7.3 Sample-size rationale

For a worst-case binomial proportion near `0.5`, a 95% interval half-width of `0.05`
requires at least

```text
ceil(1.96^2 * 0.25 / 0.05^2) = 385
```

independent trials per denominator. The balanced calibration factorial provides at least
700 negative and 800 positive mechanism-trials per mechanism. Held-out provides at least
840 negative and 960 positive. Thus the planned worst-case binomial half-widths are below
`0.04`. Scenario-level counts are not powered for precise selection and are reported
descriptively.

## 8. Prior Selection Rule

The rule is fixed before calibration.

### 8.1 Eligibility

A candidate is eligible only if, for **every** mechanism, all of the following hold on the
calibration balanced factorial:

- precision point estimate `>= 0.70` and lower 95% bootstrap bound `>= 0.60`;
- recall point estimate `>= 0.85` and lower 95% Clopper-Pearson bound `>= 0.75`;
- false-positive-rate point estimate `<= 0.15` and upper 95% Clopper-Pearson bound `<= 0.25`;
- false-negative-rate point estimate `<= 0.15` and upper 95% Clopper-Pearson bound `<= 0.25`;
- coverage point estimate `>= 0.85` and lower 95% Clopper-Pearson bound `>= 0.80`.

These are pre-registered research-screening tolerances, not clinical thresholds. They are
not derived from the Phase 1 counts. If no candidate is eligible, no prior is adopted.

### 8.2 Ranking among eligible candidates

1. Lowest maximum per-mechanism Brier score.
2. If the top two candidates differ by less than `0.01` in that maximum and their bootstrap
   intervals overlap, use lowest maximum per-mechanism log loss.
3. If still tied, use lowest maximum ECE.
4. If still tied, choose the structurally simpler prior in the order `C1 < C2 < C3 < C4`
   (fewer hyperparameters and fewer within-pattern assumptions).

The selected prior is then frozen and hashed.

### 8.3 Held-out validation

The frozen prior is run once on the held-out suite. It must satisfy the same eligibility
criteria on the held-out balanced factorial. Held-out confounded results are reported and
may limit claims, but they do not trigger a new prior search.

If the held-out criteria fail, the result is **no calibrated prior adopted**. The Phase 1
foundation remains as a research prototype. Held-out data are not reused to tune a
replacement.

## 9. Analysis Workflow

1. Freeze this protocol, candidate specifications, scenario matrix, seed list, and analysis
   code by SHA-256 before running calibration.
2. Run pre-flight kernel-equivalence checks.
3. Run the calibration suite with all candidate priors.
4. Verify posterior normalization, prior normalization, and metric denominators.
5. Compute calibration metrics and bootstrap intervals.
6. Apply the eligibility and ranking rule.
7. If no candidate is eligible, stop and report failure.
8. Freeze the selected prior weight vector and its hash.
9. Run the held-out suite exactly once.
10. Compute the same metrics and report success or failure.
11. Write a results document containing all candidates, all scenarios, and all unfavorable
    outcomes.

## 10. Reproducibility and Governance

- Every replicate records root seed, derived seed, scenario ID, true parameters, initial
  state, sample size, observation schedule, candidate prior ID, model version, code version,
  and dependency versions.
- No global RNG state is used.
- Synthetic provenance is attached to every result.
- Existing Phase 1 results and JSON files are not modified.
- All proposed prior changes are recorded only in the Phase 1b documents and, later, a
  separate implementation change.
- No real data are used.
- No Phase 2 work begins from this protocol.

## 11. Failure and Invalidation Conditions

The calibration experiment is invalid or must be restarted if:

- the kernel, operator order, likelihood, grid, or initial-state model changes during the
  experiment;
- candidate priors are modified after calibration outcomes are known;
- held-out scenarios are inspected or run before the prior is frozen;
- scenarios or seeds are dropped because their results are unfavorable;
- posterior or prior weights fail to normalize;
- metric denominators are silently changed;
- confidence intervals are replaced by point estimates in the selection decision;
- a prior is adopted despite failing the pre-registered eligibility rule;
- synthetic calibration results are presented as evidence about real populations.

## 12. Deliverables

- This protocol.
- `phase1b_candidate_priors.md`: candidate prior structures and assumptions.
- `phase1b_scenario_matrix.md`: calibration and held-out scenario matrix, seeds, counts.
- `phase1b_preregistration.md`: formal pre-registration and analysis plan.
- Future, only after review: implementation of candidate priors, calibration run, held-out
  run, and results.
