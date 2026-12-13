# Methodology: Single-locus neutral Wright-Fisher drift baseline

- **Status:** draft for review
- **Owner:** EvoProbe engine
- **Phase:** 1
- **Related code:** `backend/src/evoprobe/simulation/wright_fisher.py`
- **Related tests:** `backend/tests/test_wright_fisher_conventions.py`,
  `backend/tests/test_wright_fisher_transitions.py`,
  `backend/tests/test_wright_fisher_simulation.py`
- **Model version:** `wright_fisher-0.1`

## 1. Biological question

In a closed population with no mutation, selection, or migration, how much does a single
locus's allele frequency change from one generation to the next purely because a finite
number of offspring are sampled? This is the null evolutionary process (genetic drift)
against which the other hypotheses will later be compared.

## 2. Generative model and parameters

We use the Wright-Fisher model with non-overlapping generations. The resampling unit is
an **allele copy**, not an individual. This matters because ploidy changes the number of
copies and therefore the strength of drift.

| Symbol | Meaning | Units | Notes |
|--------|---------|-------|-------|
| `N` | population size | individuals | configurable, `N > 0` |
| `ploidy` | copies per individual | copies/individual | `haploid = 1`, `diploid = 2` |
| `M` | allele-copy count, `M = N * ploidy` | copies | the WF resampling unit |
| `Ne` | variance-effective size | allele copies | `Ne = M` for the ideal model |
| `X_t` | copies of the focal allele at generation `t` | copies | integer in `[0, M]` |
| `p_t` | focal allele frequency, `p_t = X_t / M` | dimensionless | in `[0, 1]` |
| `t` | generation index | generations | non-overlapping |

**Ploidy convention.** `ploidy` is a required field with no default, so the model cannot
silently assume diploidy. E. coli, our provisional organism, is haploid (`M = N`). Diploid
organisms use `M = 2N`.

**Effective population size.** For the ideal model, the one-generation frequency variance
is `p(1-p)/Ne` with `Ne = M` in allele-copy units. For diploid individuals the commonly
cited Ne in *individual* units is `M/2`. The model uses census size as the effective size;
`Ne != N` scenarios are out of scope for the baseline.

One generation of drift:

```
X_{t+1} | X_t  ~  Binomial(M, p_t)                 with p_t = X_t / M
```

Transition probability:

```
P(X_{t+1} = j | X_t = i) = C(M, j) * (i/M)^j * (1 - i/M)^(M-j)
```

Neutral expectations:

```
E[p_{t+1} | p_t]   = p_t                              (martingale)
Var[p_{t+1} | p_t] = p_t (1 - p_t) / M
Var[p_t]           = p_0 (1 - p_0) (1 - (1 - 1/M)^t)
P(fixation)        = p_0
```

States `0` and `M` are absorbing: once the focal allele is lost or fixed, drift alone
cannot reintroduce variation.

## 3. Likelihood / objective

Not applicable in Phase 1: this is a generative simulator, not an inference procedure.
The binomial transition kernel above will later serve as the drift likelihood term when
inference is introduced in Phase 2.

## 4. Priors and justification

None. The baseline is a forward simulator with fixed, user-supplied parameters. Priors
belong to the inference phase and are out of scope here.

## 5. Assumptions (explicit, numbered)

1. The population is closed; no migration (gene flow) into or out of it.
2. There is no mutation during the simulated window.
3. There is no selection; all allele copies are equally likely to be resampled.
4. Generations are discrete and non-overlapping.
5. Population size and ploidy are constant over the simulated window.
6. Allele copies are sampled independently each generation (binomial sampling).
7. The locus is single and effectively free of recombination for this model.
8. Census size equals effective size (ideal Wright-Fisher conditions).
9. For E. coli, the model is haploid; plasmid copy number and polyploidy are ignored.
10. Allele frequency is summarized only by the focal allele copy count; no genotype or
    haplotype structure is modelled.

## 6. Limitations and failure modes

- **Drift-only is usually not the whole story.** Real bacterial genomes experience
  recombination, horizontal gene transfer, selection, and population structure. A good
  drift fit does not prove drift is the only mechanism.
- **Census vs effective size.** Real Ne is often far below census size; using `N` as Ne
  can make drift too weak or too strong depending on the system.
- **Missing structure.** A single well-mixed population ignores geographic or host
  structure; structured populations can mimic drift or migration signals.
- **Ploidy and copy number.** E. coli is treated as haploid; rapidly replicating cells can
  carry multiple chromosome copies, which changes the effective copy count.
- **Large-M numerics.** The explicit transition matrix is O(M^2) and can underflow for very
  large M. It is a diagnostic tool; simulation samples the binomial directly.
- **Absorption.** Finite populations eventually fix or lose alleles, so long trajectories
  carry little information and must not be over-interpreted.
- **Single locus.** One locus cannot separate the four mechanisms; multi-locus data and
  the inference layer are required.

## 7. Falsification / invalidation

The drift-only baseline is invalidated for a dataset when observed allele-frequency
change is inconsistent with its neutral predictions, for example:

- systematic directional change inconsistent with the martingale expectation, or
- frequency variance outside the predicted `p_0(1-p_0)(1-(1-1/M)^t)` envelope, or
- signatures of gene flow or selection that cannot be explained by finite sampling.

Such evidence does not by itself identify the true mechanism; it only rules out drift
alone and motivates the competing models.

## 8. Validation cases

Implemented in the tests listed above:

- **Conventions:** haploid `M = N`, diploid `M = 2N`, ploidy required (no silent
  diploidy), raw integer ploidy rejected, positive population size enforced.
- **Boundaries:** frequency maps `[0, M]` to `[0, 1]`; out-of-range copy counts rejected.
- **Transition probabilities:** matrix matches the exact binomial formula for small M.
- **Row stochasticity:** every transition row sums to 1; all entries in `[0, 1]`.
- **Absorbing states:** rows for `0` and `M` are degenerate; simulated trajectories from
  `0` or `M` never change.
- **Martingale:** expected next frequency equals the current frequency.
- **One-generation variance:** matches `p(1-p)/M` exactly from the transition matrix.
- **Multi-generation variance:** matches `p_0(1-p_0)(1-(1-1/M)^t)` via exact matrix
  recursion.
- **Fixation probability:** matches `p_0` via solving the absorbing-chain equations.
- **Simulation sanity:** simulated mean/variance and fixation fraction match analytic
  expectations under Monte Carlo (seeded).
- **Reproducibility:** identical seed + config produce byte-identical trajectories;
  changing only the metadata timestamp does not change the output.
- **Property-based invariants:** trajectories stay integer-valued within `[0, M]` and
  start at the requested copy count.

## 9. Reproducibility and uncertainty

**Definition.** Reproducibility means identical stochastic outputs for the same seed,
configuration, code version, and relevant dependency versions. It explicitly does *not*
require identical timestamps or other metadata. Timestamps are recorded for audit but
must never influence stochastic output, and tests separate output reproducibility from
metadata.

All simulation entry points accept an explicit seed (via `simulate_drift_seeded`) or a
caller-supplied NumPy generator derived from the shared seeding utilities. There is no
global RNG state. Runs must record seed, full config, model version, code version,
dependency versions, and timestamp in the `RunMetadata` envelope.

Outputs are always labeled `synthetic`. Any uncertainty reported for simulation
summaries (e.g. Monte Carlo variance estimates) must state the number of replicates and
the estimator used.

## 10. Monte Carlo tolerance justification

Two validation tests are stochastic: the simulated-variance check and the
simulated-fixation check. They use a fixed seed, so their outcome is deterministic
run-to-run, but the tolerances are derived from the estimator's sampling error under the
null model rather than tuned to a particular draw.

Both tests draw `n` independent replicate trajectories from the exactly known neutral
process. "SE" below is the standard error of the summary statistic under the null model;
`tolerance / SE` is the width of the acceptance band in standard errors.

| Test | Summary statistic | Null expectation | n | Null SE | Tolerance | Tolerance / SE |
|------|-------------------|------------------|---|---------|-----------|----------------|
| variance check (M=20, p0=0.5, t=10) | mean frequency | 0.50000 | 4000 | 0.00501 | 0.02 absolute | 3.99 |
| variance check (M=20, p0=0.5, t=10) | sample variance | 0.10032 | 4000 | 0.00144 | 0.01204 (12% relative) | 8.34 |
| fixation check (M=10, p0=0.3, t=200) | fixation fraction | 0.30000 | 2000 | 0.01025 | 0.05 absolute | 4.88 |

**Variance check.** The null distribution after 10 generations is obtained by raising the
exact transition matrix to the 10th power. Its mean is 0.5 and its variance is
`0.1003158`. With `n = 4000`, `SE(mean) = sqrt(Var/n) = 0.00501`, so the absolute 0.02
mean tolerance spans 3.99 SE. The standard error of the sample variance is approximated by
`sqrt((mu4 - Var^2)/n)`, where `mu4` is the null fourth central moment; this gives
`SE(sample variance) = 0.00144`, so the 12% relative tolerance (0.01204 absolute) spans
8.34 SE. For the fixed seed used in the test, the observed deviations are `z_mean = 0.85`
and `z_var = -0.80`.

**Fixation check.** After 200 generations with `M = 10` and initial copies 3, the exact
probability that the locus is still segregating is obtained from the transient transition
matrix: `1^T Q^200 e_3 ≈ 7.913e-10`, where `Q` is the `9 x 9` submatrix over states
`1, ..., 9`. The heuristic `(1 - 1/10)^200 = 7.055e-10` is only an approximation, not the
exact finite-population survival probability. Thus fixation is effectively a Bernoulli
outcome with probability `p0 = 0.3`. With `n = 2000`,
`SE = sqrt(p0(1-p0)/n) = 0.01025`, so the 0.05 absolute tolerance spans 4.88 SE. For the
fixed seed used in the test, the observed fixation fraction is 0.309 (`z = 0.88`).

These are genuine null-model standard errors because the transition kernel is exactly
known, not empirical guesses. The tolerances are deliberately several SE wide to avoid
rejecting a correct implementation on one seed while still catching structural errors
that shift the mean or variance far outside the band. This is a validation aid, not a
hypothesis test, and no p-values are claimed.
