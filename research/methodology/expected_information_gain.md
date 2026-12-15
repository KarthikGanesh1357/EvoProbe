# Expected information gain (EIG) and sampling recommendation

Status: implemented in `backend/src/evoprobe/sampling/eig.py`.

## 1. Question

Given the current posterior over the four model families, which future sampling time
would most reduce uncertainty about which family generated the data?

## 2. Estimator (exact enumeration)

For a candidate generation `t`, the filtered latent state at the final observation is
propagated to `t` through each family's transition matrix. For every
family/parameterization with positive posterior weight, the predictive probability of
each possible future binomial count `y = 0..n` is computed exactly:

```text
L(y | H, theta) = sum_x p(x | D, H, theta) * Binomial(y | n, x/M)
p(y | H)        = sum_theta p(theta | H, D) * L(y | H, theta)
p(y)            = sum_H p(H | D) * p(y | H)
p(H | y, D)    ∝ p(H | D) * p(y | H)

EIG(t) = sum_y sum_H p(H | D) p(y | H) log[ p(H | y, D) / p(H | D) ]
```

The final form uses the joint identity `p(y) p(H | y) = p(H) p(y | H)` to avoid
underflow from multiplying tiny predictive probabilities. There is no Monte Carlo step.

## 3. Outputs and recommendation

- Per candidate: EIG and the full predictive log distribution over `y`.
- Recommended generation: the **first** supplied candidate at the maximum EIG
  (deterministic).
- Ties within `1e-12` and near-ties within `1e-6` are flagged separately. The
  recommendation is never based on differences below the tie tolerance.
- The family posterior used is recorded with the result.

`recommend_sampling(record, comparison)` uses the dataset's declared candidate
generations and, by default, the final observation's sample size.

## 4. Assumptions

1. The future observation uses the same binomial sampling model and sample size at every
   candidate time.
2. Candidates are at or after the final observation generation.
3. The `comparison` was computed from the same dataset record (same `M`, initial state,
   observations, grids, and priors).
4. Parameter values are weighted by their within-family posterior; families by their
   posterior.
5. The latent state is the filtered distribution at the final observation.

## 5. Properties and numerical notes

- Theoretical EIG is non-negative. Finite-precision estimates may be slightly negative
  and are reported unclamped; no non-negativity is enforced.
- EIG is bounded above by the entropy of the current family posterior. Both the bound
  and non-negativity are asserted in tests up to `1e-9`.
- The exact estimator is validated against a naive loop implementation on a small
  system.

## 6. Limitations and failure modes

- EIG is exact only for the configured candidates, model set, priors, grids, and sample
  size. It says nothing about times outside the candidate list.
- It does not include sequencing cost or budget constraints; equal-cost comparison only.
- With weakly identifiable families (as measured at `M = 100`), all candidates may have
  near-zero EIG. That is a real result: more sampling at those times would not help.
- Model misspecification, grid boundary effects, and prior sensitivity propagate from
  the comparison step; review the diagnostics alongside the recommendation.
- No real-world surveillance policy claim is supported.

## 7. What would invalidate use of these results

- Treating the recommendation as optimal without the posterior diagnostics.
- Using a candidate list chosen after seeing the EIG values.
- Assuming the future sample size equals the past one when the design differs.
- Claiming EIG is a biological effect measure; it is a design quantity about model
  uncertainty.
