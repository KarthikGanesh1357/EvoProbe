# Methodology: Single-locus haploid migration extension

- **Status:** draft for review
- **Owner:** EvoProbe engine
- **Phase:** 4
- **Related code:** `backend/src/evoprobe/simulation/migration.py`
- **Related tests:** `backend/tests/test_migration.py`
- **Model version:** `migration_haploid-0.1`
- **Baseline:** `wright_fisher-0.1` (unchanged)

## 1. Biological question

How does gene flow from an external source population alter allele frequencies in a finite
haploid focal population when no selection or mutation is present? This extension adds a
minimal one-way migration/gene-flow process to the neutral Wright-Fisher baseline. It is
intentionally separate from selection, mutation, inference, and adaptive sampling.

## 2. Generative model and parameters

The baseline remains the single-locus Wright-Fisher process with `M` allele copies. Phase 4
is **haploid-only**: each individual carries one allele copy, so `M = N`. E. coli, the
provisional organism, is haploid. Diploid migration is out of scope and rejected by
`MigrationConfig`.

The model tracks one focal allele in a focal population that receives gene flow from an
external source population with fixed focal-allele frequency.

| Symbol | Meaning | Units | Notes |
|--------|---------|-------|-------|
| `N` | focal population size | individuals | `N > 0` |
| `M` | allele-copy count, `M = N` | copies | haploid baseline |
| `X_t` | copies of focal allele at generation `t` | copies | integer in `[0, M]` |
| `p_t` | focal frequency, `p_t = X_t / M` | dimensionless | in `[0, 1]` |
| `q` | focal-allele frequency in external source | dimensionless | fixed, `0 <= q <= 1` |
| `m` | migration/gene-flow fraction | per generation | `0 <= m <= 1` |
| `t` | generation index | generations | non-overlapping |

### Migration/gene-flow interpretation

`m` is the fraction of the focal population's next-generation gene pool drawn from the
external source before finite sampling. `(1-m)` is the fraction drawn from the local focal
population. `q` is the source allele frequency and is treated as a constant parameter.

This is a simplified **allele-pool gene-flow model**. It does **not** represent explicit
horizontal gene transfer, plasmid transfer, conjugation, transduction, transformation,
recombination, or mobile genetic elements. Movement of bacterial cells between populations
and transfer of genetic material between bacteria are related but distinct processes; this
phase models only the former in an abstract allele-frequency form.

### Transition model

Given `X_t = i` and `p = i / M`, migration occurs before finite population sampling:

```
p_mig = (1 - m) * p + m * q.
```

Then finite sampling adds drift:

```
X_{t+1} | X_t = i  ~  Binomial(M, p_mig).
```

The exact one-generation transition probability is

```
P(X_{t+1} = j | X_t = i) = C(M, j) p_mig^j (1 - p_mig)^(M-j).
```

Conditional moments:

```
E[p_{t+1} | p_t]   = p_mig
Var[p_{t+1} | p_t] = p_mig (1 - p_mig) / M
```

Special cases:

- `m = 0`: `p_mig = p`, neutral drift recovered exactly.
- `m = 1`: `p_mig = q`, the pre-sampling frequency equals the source frequency.
- `p = q`: `p_mig = q = p`, migration alone does not change the expected frequency.
- `p < q`: `p_mig > p` (increases expected focal frequency) when `m > 0`.
- `p > q`: `p_mig < p` (decreases expected focal frequency) when `m > 0`.

## 3. Why migration occurs before sampling

The model assumes gene flow mixes source and local allele pools before the next finite
generation is sampled. This ordering makes `p_mig` the probability parameter of the
binomial resampling step and keeps migration as a deterministic mixing mechanism separate
from random genetic drift. Sampling-then-migration would define a different process.

## 4. Deterministic equilibrium interpretation

For migration alone with constant `q` and `m > 0`, the deterministic map is

```
p_{t+1}^{det} = (1-m)p_t + m q,
```

which has fixed point `p = q` and moves `p_t` toward `q`:

```
p_mig - q = (1-m)(p - q).
```

This is a deterministic migration-only equilibrium statement. It does **not** claim that a
finite stochastic population remains exactly at `q`; finite sampling causes drift around the
post-migration expectation.

## 5. Likelihood / objective

Not applicable in Phase 4: this is a generative simulator, not an inference procedure. The
binomial kernel above is a natural single-generation likelihood term for later inference,
but no likelihood or posterior is implemented here.

## 6. Priors and justification

None. Migration rate and source frequency are fixed, user-supplied parameters. Priors
belong to inference and are out of scope.

## 7. Assumptions (explicit, numbered)

1. The focal population is haploid and constant-size (`M = N`).
2. Generations are discrete and non-overlapping.
3. The external source population is effectively infinite and has fixed allele frequency `q`.
4. Migration occurs before finite population sampling each generation.
5. A fraction `m` of copies is drawn from the source; `1-m` from the focal population.
6. Allele copies are sampled independently each generation (binomial sampling).
7. No selection, mutation, recombination, or population structure beyond one focal/source.
8. The source is not affected by the focal population (one-way gene flow).
9. Census size equals effective size for the focal population.
10. The locus is represented by a focal allele versus a reference class.

## 8. Limitations and possible confounding

- **Fixed source assumption.** Real source populations change over time and experience drift.
- **One-way flow.** Bidirectional migration and metapopulation structure are not modelled.
- **No explicit HGT.** Plasmids, transposons, recombination, and gene-content transfer are
  not modelled.
- **Confounding with selection.** Directional selection can mimic migration toward a
  high-frequency source (or away from it).
- **Confounding with mutation.** Recurrent mutation can also move frequencies toward an
  equilibrium-like value.
- **Confounding with standing variation/structure.** Sampling from structured populations
  can resemble gene flow.
- **No demography.** Bottlenecks, changing population size, and age structure are absent.
- **Finite stochasticity.** Drift can obscure weak migration signals, especially for small
  `M`, small `m`, or short time series.
- **Large-`M` matrix cost.** The explicit transition matrix is `O(M^2)` and can underflow
  for very large `M`; it is a diagnostic tool.
- **Synthetic status.** Simulation outputs are synthetic. Passing tests demonstrates code
  and mathematical consistency, not biological validation.

## 9. Validation and reproducibility

Implemented in `backend/tests/test_migration.py`:

- `p_mig = (1-m)p + m q` formula and directional cases (`p<q`, `p>q`, `p==q`).
- `m=0` reproduces neutral transition matrix and seeded trajectory exactly.
- `m=1` gives pre-sampling frequency `q`; conditional mean equals `q`.
- Source boundary cases `q=0` and `q=1`.
- Transition probabilities match binomial formula with `p_mig`.
- Conditional mean/variance match analytical formulas; rows are stochastic.
- Reproducibility (same seed) and divergence (different seeds).
- Bounds/start-state property checks.
- Strict validation for rates/frequencies/copies/generations and haploid-only config.

Reproducibility follows the project definition: identical stochastic outputs for the same
seed, configuration, code version, and relevant dependency versions. Timestamps and other
metadata must not affect stochastic output. `simulate_migration_seeded` derives its RNG
from shared named-stream utilities; there is no global RNG state.

All outputs are labelled `synthetic`. Phase 4 does not estimate `m` or `q` and does not
report posterior uncertainty; identifiability and inference belong to future phases.
