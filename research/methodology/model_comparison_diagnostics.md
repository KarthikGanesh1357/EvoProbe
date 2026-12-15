# Model comparison and identifiability diagnostics

Status: implemented in `backend/src/evoprobe/models/` and
`backend/src/evoprobe/inference/` (filter, comparison, diagnostics, analysis). This note
covers the rebuilt inference stack; the old synthetic MVP is described in
`mvp_inference_eig.md`.

## 1. Biological question

Given noisy sampled allele counts through time, how much support do the data provide for
four standalone evolutionary model families (drift, selection, mutation, migration), and
can those families be told apart at all at the modeled population size? The second clause
is a diagnostic question, not an afterthought: with small `M` the families are often
nearly indistinguishable.

## 2. Generative model

Latent state `X_t` is the number of focal allele copies in `0..M`, with
`M = population_size * ploidy` (haploid `M = N` for *E. coli*). Each mechanism maps the
current frequency `p` deterministically, then Wright-Fisher resampling applies:

| Family | Frequency map `f(p)` |
|--------|----------------------|
| drift | `p` |
| selection | `p(1+s) / (1+sp)` |
| mutation | `p(1-v) + (1-p)u` |
| migration | `(1-m)p + mq` |

`X_{t+1} | X_t = i ~ Binomial(M, f(i/M))`. The same kernel is used for simulation and
inference; the rebuilt kernels are numerically identical to the legacy implementation
(bridge test in `tests/test_models.py`).

## 3. Observation model and likelihood

`Y_t | X_t ~ Binomial(n_t, X_t/M)`. Observed counts are never equated with latent
population counts. The marginal likelihood of one parameterization is computed with a
scaled forward filter in log space over the finite state space, starting from the
declared point-mass initial copy count at the initial generation (the metadata baseline
generation, default 0).

## 4. Model comparison

For family `H` with fixed grid `theta_k` and equal within-family weights `w_k`:

```text
p(D | H) = sum_k w_k * p(D | H, theta_k)
p(H | D) ∝ p(H) * p(D | H)
```

Grids (fixed before inspecting outcomes, unchanged from the previous stack):

- selection: `s in {-0.03, -0.01, 0.01, 0.03}`
- mutation: `(u,v) in {(0.01,0.01), (0.02,0.02), (0.01,0), (0,0.01)}`
- migration: `(m,q) in {(0.05,0.2), (0.05,0.8), (0.1,0.2), (0.1,0.8)}`
- drift: no free parameter

Family priors are equal by default and are always reported with the result.

## 5. Diagnostics

Every analysis reports, alongside the posterior:

- **Entropy** (nats) and **effective number of models** `exp(entropy)`.
- **Max posterior** and its family, the **runner-up**, their posterior margin, and the
  **log Bayes factor** between them (difference of family log evidences).
- **Prior sensitivity**: each family prior is doubled in turn (renormalizing) and the
  largest absolute posterior change per family is reported.
- **Grid-boundary warnings**: for the best within-family grid point, any coordinate equal
  to the minimum or maximum value present in that family's grid.
- Warnings when: the initial state is fixed at loss/fixation; the max posterior is below
  `0.5` (dispersed); the top-two log Bayes factor is below `1` (weak evidence); prior
  sensitivity exceeds `0.1`; or a family has zero marginal likelihood.

These thresholds are reporting conventions, not statistical tests. They are constants in
`inference/diagnostics.py`.

## 6. Measured power at M = 100 (honest limitation)

Recovery was measured by simulating 50 generations with sample size 1000 from an initial
20 copies, then running the standard comparison. Over 10 seeds:

| True family (parameter) | Won |
|--------------------------|-----|
| migration `(m=0.1, q=0.8)` | 10/10 |
| mutation `(u=0.02, v=0)` | 5/10 |
| selection `(s=0.03)` | 1/10 |
| drift | 2/10 |

Selection is barely identifiable at this population size: its per-generation frequency
shift is comparable to drift noise. This is a limitation of the information in the data
at `M = 100`, not something the diagnostics can repair. Only migration recovery is
asserted in the test suite.

## 7. Assumptions

1. Haploid population, `M = N` (diploid is rejected by the current inference MVP).
2. Known point-mass initial copy count at the declared initial generation.
3. Closed population except for the migration model's fixed external source.
4. Non-overlapping generations with the one-step kernels above.
5. Binomial sampling, conditionally independent observations.
6. One standalone mechanism at a time; no combined operator ordering.
7. Fixed grids and equal within-family weights; family prior reported.

## 8. Limitations and failure modes

- Confounding: families can produce similar trajectories; posteriors may be dispersed or
  favor the wrong family.
- Grid dependence: results condition on coarse grids; boundary warnings flag only the
  most obvious case.
- Small `M` and few time points reduce power, as measured in section 6.
- Boundary initial states (0 or M) make mechanisms unidentifiable.
- Model misspecification: real evolution may combine mechanisms or violate WF assumptions.
- The binomial observation model ignores sequencing error, coverage bias, and population
  structure.
- No real-data validation: the LTEE datasets are analyzed under a declared modeled
  population size, not their true ~10^7.

## 9. What would invalidate use of these results

- Treating posterior probabilities as biological proof or exclusive mechanism claims.
- Reading the ranking when the weak-evidence warning is present.
- Presenting a grid or prior chosen after inspecting outcomes without disclosure.
- Ignoring boundary, dispersion, prior-sensitivity, or zero-evidence warnings.
- Applying synthetic-fixture conclusions to real surveillance data without a separate
  validation protocol.
