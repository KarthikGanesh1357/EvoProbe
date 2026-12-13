# Methodology: Single-locus haploid selection extension

- **Status:** draft for review
- **Owner:** EvoProbe engine
- **Phase:** 2
- **Related code:** `backend/src/evoprobe/simulation/selection.py`
- **Related tests:** `backend/tests/test_selection.py`
- **Model version:** `selection_haploid-0.1`
- **Baseline:** `wright_fisher-0.1` (unchanged)

## 1. Biological question

Does a constant fitness difference at a single locus change allele frequencies beyond what
finite-population sampling alone would produce? This extension adds directional viability
selection to the neutral Wright-Fisher baseline. It is the simplest selection model and is
intentionally separate from mutation, migration, inference, and adaptive sampling.

## 2. Generative model and parameters

The baseline remains the single-locus Wright-Fisher process with `M` allele copies. Phase 2
is **haploid-only**: each individual carries one allele copy, so `M = N`, and there is no
dominance. E. coli, the provisional organism, is haploid. Diploid selection with dominance
is out of scope and is rejected by `SelectionConfig`.

| Symbol | Meaning | Units | Notes |
|--------|---------|-------|-------|
| `N` | population size | individuals | `N > 0` |
| `M` | allele-copy count, `M = N` | copies | haploid baseline |
| `X_t` | copies of the focal allele at generation `t` | copies | integer in `[0, M]` |
| `p_t` | focal frequency, `p_t = X_t / M` | dimensionless | in `[0, 1]` |
| `s` | selection coefficient | per generation | dimensionless, `s > -1` |
| `w_focal` | relative fitness of focal carriers | dimensionless | `1 + s` |
| `w_reference` | relative fitness of reference carriers | dimensionless | `1` |
| `t` | generation index | generations | non-overlapping |

### Fitness interpretation

Fitness is **relative viability** before the next generation is sampled. A focal allele
carrier is expected to contribute `1 + s` surviving/reproductive copies for every `1`
contributed by a reference carrier. Only the ratio `w_focal / w_reference = 1 + s` is
identified; absolute fitness is not modelled.

- `s > 0`: focal allele is beneficial.
- `s = 0`: neutral; the baseline is recovered exactly.
- `-1 < s < 0`: focal allele is deleterious.
- `s <= -1`: rejected. At `s = -1` the focal allele has zero relative fitness and the
  model is degenerate (especially at `p = 1`); below `-1` relative fitness would be
  negative.

Selection is constant through time and frequency-independent. There is no dominance,
epistasis, sex-specific fitness, or environmental dependence.

### Transition model

Given `X_t = i` and `p = i / M`, viability selection changes the expected frequency to

```
p_s = p (1 + s) / (1 + s p).
```

The deterministic change per generation is therefore

```
Delta p = p_s - p = s p (1 - p) / (1 + s p).
```

Then finite sampling adds drift:

```
X_{t+1} | X_t = i  ~  Binomial(M, p_s).
```

The exact one-generation transition probability is

```
P(X_{t+1} = j | X_t = i) = C(M, j) p_s^j (1 - p_s)^(M - j).
```

Conditional moments:

```
E[p_{t+1} | p_t]   = p_s
Var[p_{t+1} | p_t] = p_s (1 - p_s) / M
```

With `s = 0`, `p_s = p` and the neutral transition kernel is reproduced exactly. States
`0` and `M` remain absorbing for every admissible `s`: `p = 0` maps to `p_s = 0`, and
`p = 1` maps to `p_s = 1`.

For weak selection, `|s| << 1`, the leading behaviour is `Delta p ~= s p (1 - p)`; this
approximation is useful for intuition but is not used by the simulator.

## 3. Likelihood / objective

Not applicable in Phase 2: this is a generative simulator, not an inference procedure. The
binomial kernel above is the natural single-generation likelihood term for a later
inference phase, but no likelihood or posterior is implemented here.

## 4. Priors and justification

None. Selection strength is a fixed, user-supplied parameter. Priors belong to inference
and are out of scope.

## 5. Assumptions (explicit, numbered)

1. The population is closed; there is no migration.
2. There is no mutation during the simulated window.
3. Selection is constant in time and independent of allele frequency.
4. The organism is haploid: one allele copy per individual, no dominance.
5. Selection acts as a relative viability difference before finite sampling each generation.
6. Only the relative fitness ratio matters; absolute fitness is not modelled.
7. Generations are discrete and non-overlapping.
8. Population size and ploidy are constant.
9. Allele copies are sampled independently each generation (binomial sampling).
10. The locus is single and effectively free of recombination.
11. Census size equals effective size (ideal Wright-Fisher conditions).
12. The data are summarized by a focal allele and a reference class; other alleles are
    collapsed into the reference class.

## 6. Limitations and failure modes

- **Drift can overwhelm weak selection.** The expected selection response per generation is
  `s p (1-p) / (1+sp)`, while sampling noise has standard deviation of order
  `sqrt(p(1-p)/M)`. With small `M`, short time series, or `|s|` near or below `1/M`,
  selection and drift can produce indistinguishable frequency paths.
- **Single trajectories are not evidence of selection.** Many drift-only paths can resemble
  a selected path. Replication, longer time series, and independent fitness information
  improve power; this simulator alone does not establish selection in real data.
- **Confounding mechanisms.** Migration of a beneficial allele, standing variation,
  mutation, population bottlenecks, population structure, and linked selection
  (hitchhiking) can mimic directional selection. A good fit to this model does not prove
  that selection is the cause.
- **Constant-`s` assumption.** Fluctuating, episodic, or environment-dependent selection is
  not modelled. A constant-`s` fit can hide time-varying selection.
- **Haploid-only scope.** Diploid genotypes, dominance, overdominance, and heterozygote
  effects are not modelled.
- **Frequency dependence.** Negative or positive frequency-dependent selection is not
  modelled and can generate dynamics that resemble drift or migration.
- **Relative, not absolute, fitness.** The model identifies a fitness ratio, not
  fecundity, survival, or a specific trait.
- **Absorption.** Once the focal allele fixes or is lost, the locus carries no further
  information about selection in this model.
- **Large-`M` matrix cost.** The explicit transition matrix is `O(M^2)` and can underflow
  for very large `M`; it is a diagnostic tool. The simulator samples the binomial directly.
- **Synthetic status.** All simulator outputs are synthetic. Parameter-recovery exercises
  are method demonstrations, not biological findings.

## 7. When selection cannot be distinguished from drift

This is a central limitation, not a peripheral caveat.

- **Weak-selection regime.** Over `t` generations the cumulative selection signal is
  approximately `s p (1-p) t` for small `|s|`, while drift contributes a standard
  deviation of approximately `sqrt(p(1-p)(1-(1-1/M)^t))` to the frequency. If the signal is
  small relative to that noise, a single trajectory cannot separate selection from drift.
  This is a heuristic power diagnostic, not a formal test.
- **Small populations.** At small `M`, drift is strong and can move frequencies by large
  amounts in either direction, even when `s` is nonzero.
- **Short or sparse time series.** Few sampled generations provide few independent
  observations of the selection response.
- **Low or high frequencies.** Near `p = 0` or `p = 1`, both the deterministic selection
  response and the available variation become small.
- **Single population, single locus.** One trajectory at one locus provides no replication
  to estimate the drift variance or to separate selection from migration, mutation, or
  structure.
- **Confounded signals.** A selective sweep, a migration pulse, and standing-variation
  selection can all produce a rising focal allele.
- **No independent fitness data.** Allele-frequency data alone cannot identify which
  phenotype or environment is selected, or whether fitness differences are causal.

Operational consequences:

- Do not claim selection from a single synthetic or real trajectory.
- Report the posterior/confidence interval for `s` only when inference is implemented, and
  explicitly report overlap with `s = 0`.
- Require replicated populations, multiple time points, and/or independent fitness assays
  before making a selection claim.
- In later model comparison, treat `s = 0` as a competing model and report identifiability
  diagnostics rather than a single best-model verdict.

## 8. Falsification / invalidation

The constant-`s` haploid selection model is invalidated or inappropriate when:

- the organism is diploid and dominance cannot be ignored;
- allele-frequency change is driven by migration, mutation, or population structure;
- selection is frequency-dependent, fluctuating, or environment-specific;
- replicated populations with the same initial state show heterogeneity beyond drift;
- observed changes are inconsistent with the selection-plus-drift transition kernel, even
  after accounting for sampling error; or
- the focal/reference collapse hides multi-allelic or haplotype structure.

Failure to detect selection does **not** falsify selection; it may simply reflect low
statistical power. Conversely, a good fit does not prove selection, because drift and
confounders can mimic it.

## 9. Validation cases

Implemented in `backend/tests/test_selection.py`:

- **Fitness convention:** focal relative fitness equals `1 + s`; the baseline copy count is
  preserved.
- **Analytical response:** `p_s = p(1+s)/(1+sp)` matches explicit values, increases for
  `s > 0`, and decreases for `s < 0`.
- **Conditional mean and variance:** the exact selection transition matrix reproduces
  `p_s` and `p_s(1-p_s)/M` for beneficial, neutral, and deleterious coefficients.
- **Transition probabilities:** match the binomial formula with the selected frequency.
- **Row stochasticity:** all matrix rows sum to one and entries are in `[0, 1]`.
- **Absorbing boundaries:** `0` and `M` stay fixed in the matrix and in simulation.
- **Zero selection:** both the transition matrix and simulated trajectories reproduce the
  neutral baseline exactly, using the same RNG stream.
- **Reproducibility:** same seed and configuration produce identical trajectories.
- **Bounds and start state:** trajectories are integer-valued, stay in `[0, M]`, and start
  at the requested copy count.
- **Input boundaries:** initial copies and generations are range-checked and strictly
  integer-validated; `s <= -1`, non-finite `s`, booleans, non-real coefficients, diploid
  baselines, and invalid baseline objects are rejected.

## 10. Reproducibility and uncertainty

Reproducibility follows the project definition: identical stochastic outputs for the same
seed, configuration, code version, and relevant dependency versions. Timestamps and other
metadata must not affect stochastic output. `simulate_selection_seeded` derives its RNG
from the shared named-stream utilities; there is no global RNG state.

All outputs are labelled `synthetic`. Phase 2 does not estimate `s` or report posterior
uncertainty; it only simulates from a known `s`. Uncertainty in estimated selection
coefficients, model comparison, and identifiability diagnostics belong to the future
inference phase.
