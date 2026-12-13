# Methodology: Single-locus haploid mutation extension

- **Status:** draft for review
- **Owner:** EvoProbe engine
- **Phase:** 3
- **Related code:** `backend/src/evoprobe/simulation/mutation.py`
- **Related tests:** `backend/tests/test_mutation.py`
- **Model version:** `mutation_haploid-0.1`
- **Baseline:** `wright_fisher-0.1` (unchanged)

## 1. Biological question

How do recurrent point-mutation-like allele-state changes alter allele frequencies in a
finite haploid population when no selection or migration is present? This extension adds a
minimal two-allele forward/backward mutation process to the neutral Wright-Fisher baseline.
It is intentionally separate from selection, migration, inference, and adaptive sampling.

## 2. Generative model and parameters

The baseline remains the single-locus Wright-Fisher process with `M` allele copies. Phase 3
is **haploid-only**: each individual carries one allele copy, so `M = N`. E. coli, the
provisional organism, is haploid. Diploid mutation is out of scope and rejected by
`MutationConfig`.

The model tracks one focal allele against a reference class (all non-focal alleles
collapsed). Mutation is modelled as recurrent state change between these two classes.

| Symbol | Meaning | Units | Notes |
|--------|---------|-------|-------|
| `N` | population size | individuals | `N > 0` |
| `M` | allele-copy count, `M = N` | copies | haploid baseline |
| `X_t` | copies of the focal allele at generation `t` | copies | integer in `[0, M]` |
| `p_t` | focal frequency, `p_t = X_t / M` | dimensionless | in `[0, 1]` |
| `u` | forward mutation rate | per generation | `P(reference -> focal)`, `0 <= u <= 1` |
| `v` | backward mutation rate | per generation | `P(focal -> reference)`, `0 <= v <= 1` |
| `t` | generation index | generations | non-overlapping |

### Mutation interpretation

- `u` is the probability that a reference allele copy becomes the focal allele in one
  generation.
- `v` is the probability that a focal allele copy becomes the reference class in one
  generation.
- `u = v = 0` is neutral drift (exact baseline recovery).

This is a **recurrent two-allele** model: the same allele state can be entered repeatedly.
It does not represent the identity of a newly arisen molecular mutation.

### New mutation versus standing genetic variation

A **new mutation** is a molecular change that creates a novel allele state in a lineage.
**Standing genetic variation** is pre-existing polymorphism already present in the
population before the observation window. This Phase 3 model represents neither process in
that full biological sense. It represents recurrent state transitions between a focal
allele and a reference class at an already-defined locus. It can be used as a simple
mutation mechanism in later method tests, but it cannot by itself identify whether observed
alleles arose as new mutations or were sampled from standing variation.

### Transition model

Given `X_t = i` and `p = i / M`, mutation occurs before finite population sampling:

```
p_mut = p (1 - v) + (1 - p) u = u + p (1 - u - v).
```

Then finite sampling adds drift:

```
X_{t+1} | X_t = i  ~  Binomial(M, p_mut).
```

The exact one-generation transition probability is

```
P(X_{t+1} = j | X_t = i) = C(M, j) p_mut^j (1 - p_mut)^(M - j).
```

Conditional moments:

```
E[p_{t+1} | p_t]   = p_mut
Var[p_{t+1} | p_t] = p_mut (1 - p_mut) / M
```

With `u = v = 0`, `p_mut = p` and the neutral transition kernel is reproduced exactly.

When `u + v > 0`, the deterministic mutation map has a fixed point

```
p* = u / (u + v),
```

and the deterministic update moves `p` toward `p*`:

```
p_mut - p* = (1 - u - v) (p - p*).
```

This is a deterministic equilibrium of the mutation map, not a claim that finite-population
trajectories become fixed at `p*`.

## 3. Why mutation occurs before sampling

The model assumes allele-state changes occur in the parental/gametic state before the next
generation is formed by finite sampling. This ordering makes `p_mut` the probability
parameter of the binomial resampling step and keeps mutation as a state-change mechanism
separate from random genetic drift. The alternative (sample then mutate) would define a
different generative process; the chosen ordering is stated explicitly and implemented
consistently in the transition matrix and simulator.

## 4. Likelihood / objective

Not applicable in Phase 3: this is a generative simulator, not an inference procedure. The
binomial kernel above is a natural single-generation likelihood term for later inference,
but no likelihood or posterior is implemented here.

## 5. Priors and justification

None. Mutation rates are fixed, user-supplied parameters. Priors belong to inference and
are out of scope.

## 6. Assumptions (explicit, numbered)

1. The population is closed; there is no migration.
2. There is no selection.
3. The organism is haploid: one allele copy per individual.
4. The locus is represented as two classes: focal allele and reference class.
5. Forward and backward mutation rates are constant in time and independent of frequency.
6. Mutation occurs before finite population sampling each generation.
7. Each copy mutates independently according to `u` or `v`.
8. Generations are discrete and non-overlapping.
9. Population size is constant.
10. Allele copies are sampled independently each generation (binomial sampling).
11. Census size equals effective size (ideal Wright-Fisher conditions).
12. Recurrent mutation is allowed; mutation does not create a uniquely identified new
    allele state.

## 7. Limitations and failure modes

- **Two-allele simplification.** Real loci can have many alleles and molecular states.
  Collapsing non-focal alleles into one reference class hides allele identity.
- **Not infinite-sites.** The model does not represent unique new mutations at new sites;
  it cannot model infinite-sites genealogies or segregating-site counts.
- **Recurrent mutation simplification.** Real mutation processes depend on sequence context,
  repair, mutation spectra, and rate heterogeneity. Constant `u` and `v` are abstractions.
- **No standing-variation model.** Initial polymorphism is represented only as an initial
  focal copy count, not as a coalescent/history of ancestral variation.
- **No selection or linkage.** Mutation-selection balance, hitchhiking, background
  selection, and linked loci are out of scope.
- **No migration.** Gene flow can mimic or mask mutation-driven frequency change.
- **Finite-population stochasticity.** Even with a deterministic mutation equilibrium, drift
  can move finite populations far from `p*`; small `M` makes mutation effects hard to
  distinguish from drift.
- **Boundary behavior.** Unlike pure drift, one-way mutation can make `0` or `M`
  non-absorbing in expectation (e.g., `u>0` at `p=0`). This is model behavior, not a claim
  about real irreversible fixation.
- **Large-`M` matrix cost.** The explicit transition matrix is `O(M^2)` and can underflow
  for very large `M`; it is a diagnostic tool.
- **Synthetic status.** Simulation outputs are synthetic. Passing tests demonstrates code
  and mathematical consistency, not biological validation.

## 8. Analytical validation

Implemented in `backend/tests/test_mutation.py`:

- **Mutation equation:** `post_mutation_frequency` matches `p(1-v) + (1-p)u`.
- **Directional effects:** forward mutation increases focal frequency when `p < 1`, `u > 0`,
  `v = 0`; backward mutation decreases focal frequency when `p > 0`, `v > 0`, `u = 0`.
- **Boundary behavior:** with `v = 0`, `p = 1` is unchanged by forward mutation; with
  `u = 0`, `p = 0` is unchanged by backward mutation; one-way mutation creates nonzero
  expected movement from the opposite boundary.
- **Deterministic equilibrium:** `p* = u/(u+v)` is a fixed point when defined, and the
  deterministic map moves frequencies toward it.
- **Transition probabilities:** match the binomial formula with `p_mut`.
- **Conditional moments:** matrix mean equals `p_mut`; matrix variance equals
  `p_mut(1-p_mut)/M`.
- **Row stochasticity:** rows sum to one and entries are in `[0, 1]`.
- **Zero-mutation equivalence:** mutation matrix and seeded simulation reproduce neutral
  drift exactly.
- **Integration distinction:** neutral, selection-only, and mutation-only models produce
  different transition matrices for the same baseline where expected.
- **Reproducibility and bounds:** same seed/config give identical trajectories; trajectories
  stay integer-valued in `[0, M]`.
- **Validation:** rates outside `[0,1]`, non-finite/non-real/boolean rates, diploid
  baselines, and invalid copy/generation inputs are rejected.

## 9. Reproducibility and uncertainty

Reproducibility follows the project definition: identical stochastic outputs for the same
seed, configuration, code version, and relevant dependency versions. Timestamps and other
metadata must not affect stochastic output. `simulate_mutation_seeded` derives its RNG from
shared named-stream utilities; there is no global RNG state.

All outputs are labelled `synthetic`. Phase 3 does not estimate mutation rates or report
posterior uncertainty; uncertainty quantification and identifiability diagnostics belong to
future inference phases.
