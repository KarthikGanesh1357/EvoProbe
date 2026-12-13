# Phase 1b Candidate Prior Specifications

- **Status:** proposed for review only; no candidate is implemented or adopted
- **Scope:** prior weights over the existing combined-mechanism grid
- **Model version under study:** `combined_mechanism-0.1`
- **Provenance:** synthetic calibration design
- **Do not use Phase 1 outcomes to choose a candidate.** Phase 1 is used only to diagnose
  the structural defect in the current equal-parameter prior. Candidate hyperparameters
  below are fixed from explicit structural assumptions before the calibration run.

## 1. Invariants

These specifications do not change:

1. the haploid combined transition kernel;
2. the fixed operator order `mutation -> migration -> selection -> drift`;
3. the binomial drift step;
4. the standing-variation initial-state construction;
5. the existing inference grid;
6. the likelihood, forward filter, or activation-threshold definition.

Only prior weights over the existing parameterizations may differ. Any proposal that changes
the kernel or grid is out of scope for Phase 1b.

## 2. Why the Current Equal-Parameter Prior Fails

Let `z = (z_mut, z_mig, z_sel) in {0,1}^3` be an activation pattern. The current
parameterization grid has:

| Pattern class | Number of parameterizations `n_z` |
|---------------|-----------------------------------|
| none active | 1 |
| exactly one active | 4 each, 12 total |
| exactly two active | 16 each, 48 total |
| all three active | 64 |
| total | 125 |

Each process is active in `100/125 = 0.8` of the grid.

An equal prior over parameterizations sets `pi(theta) = 1/125`. Therefore the induced prior
over activation patterns is

```text
pi(z) = n_z / 125 = 4^|z| / 125
      = 0.8^|z| * 0.2^(3-|z|).
```

This is **not** a uniform prior over the eight mechanism hypotheses. It is exactly an
independent Bernoulli(0.8) prior for each mechanism. Consequences:

- prior probability each mechanism is active: `0.8`;
- prior probability no mechanism is active: `0.008`;
- prior probability all three are active: `0.512`;
- prior odds active versus inactive: `4:1` for every mechanism;
- the all-active pattern is `64` times more probable than the all-off pattern.

The inference reports `P(mechanism active | D)` by summing posterior mass over every grid
point with that mechanism active. Even when active and inactive parameterizations have
similar likelihoods, the equal-parameter prior leaves substantial active mass. At a decision
threshold of `0.5`, the prior already classifies every mechanism as active before any data
are seen. Short synthetic series with sampling noise cannot reliably overcome that.

A second, separate issue is dynamic neutrality. Migration is labeled active when `m > 0`,
even if the source frequency equals the current focal frequency (`q = p`). Some Phase 1
migration grid points had `q = 0.2` while the initial fixed state was `p0 = 0.2`; those
parameterizations are dynamically drift-only but still count as migration-active. This is
not the main cause of the equal-prior artifact, but it is a genuine activation-label
ambiguity. Phase 1b keeps near-neutral source frequencies only in explicitly labelled
stress scenarios.

## 3. Notation

- `G`: the existing 125-point combined grid.
- `theta in G`: one combined parameterization.
- `z(theta)`: its activation pattern.
- `G_z`: the subset of `G` with pattern `z`.
- `k = |z|`: number of active processes.
- `n_z = |G_z|`: grid size for that pattern.
- `p_m`: prior probability that mechanism `m` is active.
- `K = sum_m z_m`: number of active mechanisms.
- `pi(theta)`: prior weight; must be non-negative and sum to one over `G`.
- `pi(z) = sum_{theta in G_z} pi(theta)`.

All candidates use `pi(theta | z) = 1/n_z` unless explicitly stated. This "uniform within
pattern" rule prevents grid-count artifacts from re-entering inside a pattern.

## 4. Candidate Set

Reference priors are evaluated for continuity but are not eligible for adoption.

| ID | Prior structure | Fixed hyperparameters | Implied `p_m` | `P(no active)` | `P(all active)` | Status |
|----|-----------------|-----------------------|---------------|----------------|-----------------|--------|
| R0 | Equal over parameterizations | none | 0.80 | 0.008 | 0.512 | reference, not eligible |
| R1 | Independent activation, neutral | `p0 = 0.5` | 0.50 | 0.125 | 0.125 | Phase 1 post-hoc reference, not eligible |
| C1 | Independent activation, sparse | `p0 = 0.25` | 0.25 | 0.4219 | 0.0156 | candidate |
| C2 | Truncated-Poisson number active | `lambda = 1` | 0.3125 | 0.375 | 0.0625 | candidate |
| C3 | Hierarchical Beta-Bernoulli | `Beta(1, 3)` | 0.25 | 0.50 | 0.05 | candidate |
| C4 | C3 activation + value priors | `Beta(1, 3)` | 0.25 | 0.50 | 0.05 | candidate |
| C5 | Mechanism-specific elicited prior | not yet elicited | not fixed | not fixed | not fixed | deferred, not eligible |

`R0` and `R1` are included only so calibration can quantify the improvement. `C5` is a
placeholder for a later expert-elicitation cycle and is not evaluated here.

### C0/R0: Equal Prior Over Parameterizations (Current Baseline)

```text
pi(theta) = 1 / 125
pi(z) = 4^|z| / 125
```

- **Assumption:** every grid point is equally plausible a priori.
- **Reality:** this implicitly treats mechanisms as independently active with probability
  `0.8` and favors complex models by a factor of `4` per active mechanism.
- **Use:** diagnostic reference only. It is not eligible for adoption.

### R1: Independent Activation With `p0 = 0.5` (Phase 1 Post-Hoc Reference)

```text
pi(z) = 0.5^|z| * 0.5^(3-|z|) = 1/8
pi(theta | z) = 1/n_z
```

- **Assumption:** mechanisms are exchangeable and each is active with probability `0.5`.
- **Problem:** the decision threshold is also `0.5`, so the prior sits exactly on the
  classification boundary. Weak data produce both false positives and false negatives.
- **Use:** continuity reference only; not eligible for adoption.

### C1: Fixed Sparse Independent Activation

```text
pi(z) = 0.25^|z| * 0.75^(3-|z|)
pi(theta | z) = 1/n_z
```

- **Assumption:** mechanisms are exchangeable; each has prior odds `1:3` of being active;
  expected number active is `0.75`.
- **Rationale:** a deliberately sparse reference that does not use the Phase 1 outcome.
  It represents a conservative screening belief that most single-window datasets will not
  contain all three processes.
- **Risk:** if the calibration design contains many multi-mechanism scenarios, this prior
  may under-call active mechanisms. Calibration measures that trade-off.
- **Eligibility:** candidate.

### C2: Sparsity on the Number of Active Mechanisms

```text
K ~ TruncatedPoisson(lambda = 1) on K in {0,1,2,3}
pi(z) = P(K = |z|) / C(3, |z|)
pi(theta | z) = 1/n_z
```

- **Assumption:** mechanisms are exchangeable conditional on the number active; the number
  active follows a sparse count distribution with expected value `0.9375` after
  truncation.
- **Rationale:** separates "how many processes are active" from "which processes are
  active." This is a direct response to the equal prior's complexity bias without choosing
  per-mechanism activation probabilities.
- **Risk:** expected `K` is close to one but not exactly one; the truncation at three is a
  modeling convenience.
- **Eligibility:** candidate.

### C3: Hierarchical Beta-Bernoulli Activation

```text
p ~ Beta(a, b)
z_m | p ~ Bernoulli(p), independently for m in {mutation, migration, selection}
pi(z) = B(a + |z|, b + 3 - |z|) / B(a, b)
pi(theta | z) = 1/n_z
```

with fixed `a = 1`, `b = 3`.

- **Assumption:** mechanisms are exchangeable; the common activation probability is
  uncertain and sparse a priori, with prior mean `0.25`.
- **Rationale:** unlike C1, the activation rate is integrated rather than fixed; unlike R0,
  the grid count cannot inflate activation probability. The induced prior is
  Beta-binomial, not independent Bernoulli with a point value.
- **Risk:** the Beta hyperparameters still encode a sparsity belief. They are fixed before
  calibration and are not selected from Phase 1.
- **Eligibility:** candidate.

### C4: C3 Activation Plus Within-Active Value Priors

Activation is exactly C3 (`Beta(1, 3)`), but parameter values within an active pattern are
weighted as follows:

- **Mutation active:** three direction classes are equiprobable: both directions,
  forward-only, backward-only. If both directions are active, the two rate pairs
  `(0.01, 0.01)` and `(0.02, 0.02)` are equiprobable. This gives class weights
  `1/3, 1/3, 1/3` instead of the uniform-grid weights `1/2, 1/4, 1/4`.
- **Selection active:** sign is symmetric and magnitudes are uniform within sign. The
  existing four values already satisfy this, so no numerical change from uniform-within-
  pattern.
- **Migration active:** migration-rate levels are uniform; source-frequency values are
  treated symmetrically. The existing grid already satisfies this when the grid is viewed
  as `q` and `1 - q`.
- **Inactive mechanisms:** set to their neutral values.

- **Assumption:** mutation direction classes are exchangeable as classes, not as raw grid
  rows; selection has no preferred sign; source frequency has no preferred side of `0.5`.
- **Rationale:** tests whether part of the activation problem is caused by within-pattern
  grid imbalance, especially the current over-weighting of equal forward/backward mutation
  rates.
- **Risk:** it may over-weight single-direction mutation. The experiment measures this.
- **Eligibility:** candidate.

### C5: Mechanism-Specific Elicited Prior (Deferred)

A future prior may use different activation probabilities `p_m` for mutation, migration,
and selection, with an explicit expert-elicitation record. It would still use the existing
kernel and grid. No numeric values are proposed here because doing so without elicitation
would fabricate domain evidence.

- **Status:** not eligible for Phase 1b.
- **Prerequisite:** a separate, documented elicitation protocol with named experts, fixed
  questions, and pre-registered aggregation rules.

## 5. Prior Predictive Checks (Required Before Calibration)

For every eligible candidate, before any calibration outcome is inspected:

1. Verify `sum(theta) pi(theta) = 1` and all weights are non-negative.
2. Report `pi(z)` for all eight patterns and `p_m` for all three mechanisms.
3. Report the implied distribution of `K`.
4. Simulate a small fixed set of prior-predictive trajectories using the unchanged combined
   kernel, with a fixed seed, and report the distribution of boundary states, final
   frequencies, and observation counts. These are implementation checks, not outcome-based
   prior selection.
5. Verify that no candidate's prior weights depend on scenario truth, observed data, or
   Phase 1 results.

## 6. Assumptions Common to All Candidates

1. The eight activation patterns are the appropriate mechanism-level hypotheses.
2. "Active" means a non-neutral generating parameter, not necessarily a statistically
   detectable dynamical effect.
3. Mechanisms are exchangeable in R0-R1, C1-C3. C4 retains exchangeable activation but
   changes within-pattern value assumptions.
4. The existing fixed grid is the parameter space for Phase 1b; no continuous prior is
   introduced.
5. Drift is always present and is not an activation indicator.
6. Standing variation is an initial-state condition, not an activation indicator.
7. The decision threshold is fixed at `0.5` for primary activation metrics.
8. No candidate is selected from Phase 1 outcomes.

## 7. What Would Invalidate a Candidate

- Prior weights do not normalize or contain negative values.
- The induced activation probability differs from its stated formula.
- Prior-predictive checks reveal a coding or grid-canonicalization error.
- The candidate changes the kernel, operator order, grid, or likelihood.
- The candidate is selected or modified after inspecting held-out outcomes.
- The candidate is presented as a real-world prevalence estimate rather than a
  pre-registered modeling assumption.
