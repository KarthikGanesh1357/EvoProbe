# MVP Bayesian Inference and EIG (Synthetic Demonstration)

Status: superseded. Inference and model comparison are documented in
`model_comparison_diagnostics.md`, and EIG in `expected_information_gain.md`. This note
is kept as the record of the original synthetic MVP specification.

## 1. Biological question

Given noisy sampled allele counts through time, how much support do the data provide for
four standalone evolutionary model families (drift, selection, mutation, migration), and
which future sampling time would most reduce uncertainty among those families?

The four models are competing statistical descriptions, not mutually exclusive biological
truths. Real populations can combine mechanisms, and the MVP does not claim causal
identification.

## 2. Generative model used for synthetic data

The user selects one standalone data-generating model:

- Drift: `X_{t+1} | X_t ~ Binomial(M, X_t/M)`.
- Selection: `p_s = p(1+s)/(1+sp)`, then `X_{t+1} | X_t ~ Binomial(M, p_s)`.
- Mutation: `p_mut = p(1-v) + (1-p)u`, then `X_{t+1} | X_t ~ Binomial(M, p_mut)`.
- Migration: `p_mig = (1-m)p + mq`, then `X_{t+1} | X_t ~ Binomial(M, p_mig)`.

`M = N` is the haploid allele-copy count. The initial copy count is treated as known.
Latent trajectories and observations use independent named RNG streams derived from the
explicit seed.

## 3. Observation model and likelihood

At observation generation `t`, the sampled focal count is modelled as

```text
Y_t | X_t ~ Binomial(n_t, X_t / M)
```

Observed counts are not equated with the latent population copy count. The likelihood for
one parameterized model is computed with a scaled forward algorithm over the finite latent
state space `0..M`, using the existing one-generation transition matrices.

For a family with parameter grid `theta_k` and equal within-family prior weights `w_k`,

```text
p(D | H) = sum_k w_k * p(D | H, theta_k)
```

Model evidence is computed in log space. Equal family priors are used by default. Model
posteriors are normalized over the four families.

## 4. Fixed parameter grids

These grids are fixed before synthetic recovery tests and are returned in every analysis
response:

- Selection: `s in {-0.03, -0.01, 0.01, 0.03}`
- Mutation: `(u,v) in {(0.01,0.01), (0.02,0.02), (0.01,0), (0,0.01)}`
- Migration: `(m,q) in {(0.05,0.2), (0.05,0.8), (0.1,0.2), (0.1,0.8)}`
- Drift: no additional parameter

The model-family prior and within-family weights are equal and normalized. Priors and
grids must not be adjusted based on observed outcomes.

## 5. Expected information gain

For each future candidate time, the latent state distribution is propagated under each
family and parameter value from the final observation. Parameter values are weighted by
their conditional posterior weights within the family. The predictive distribution over
all possible future binomial counts is enumerated exactly.

EIG is the mutual information between the model-family label and the future observation:

```text
EIG(t) = sum_y p(y) * sum_H p(H | y, D) log[ p(H | y, D) / p(H | D) ]
```

It is computed by exact enumeration, not Monte Carlo. Theoretical EIG is non-negative;
finite-precision values are reported unclamped. Ties within `1e-12` are flagged as ties,
and near-ties within `1e-6` are flagged separately. The recommended time is the first
candidate at the maximum EIG among the supplied feasible times, deterministically.

## 6. Assumptions

1. Haploid population with `M = N`.
2. Known initial allele-copy count.
3. Closed population except for the migration model's fixed external source.
4. Non-overlapping generations and the existing one-step transition models.
5. Binomial sampling of sequenced allele copies.
6. Observations are conditionally independent given the latent trajectory.
7. One standalone mechanism at a time; no combined operator ordering is inferred.
8. Fixed parameter grids and equal model-family priors.
9. The future observation uses the same sample size for every candidate time.

## 7. Limitations and failure modes

- Confounding: different mechanisms can produce similar trajectories; posteriors may be
  spread or favor the wrong family.
- Grid dependence: posterior probabilities condition on coarse, fixed grids and priors.
- Small samples: low sequencing depth and few time points reduce information.
- Boundary states: initial fixation/loss makes mechanisms unidentifiable.
- Model misspecification: real evolution may combine mechanisms or violate WF assumptions.
- Computational bounds: the MVP caps `M <= 100`, generations `<= 120`, observations
  `<= 25`, and candidates `<= 8` for interactive runtime.
- No real-data validation, no clinical or surveillance policy claim.

## 8. What would invalidate use of these results

- Treating posterior probabilities as biological proof or exclusive mechanism claims.
- Using a grid or prior chosen after inspecting outcomes without disclosure.
- Applying the synthetic workflow to real data without a separate validation protocol.
- Ignoring warnings about weak evidence, ties, boundaries, or confounding.
- Assuming the binomial sampling model is adequate without checking the sampling design.
