# Combined-mechanism inference in the rebuilt stack

Status: implemented in `backend/src/evoprobe/models/combined.py` and
`backend/src/evoprobe/inference/combined_mechanisms.py`.

## 1. Question

Rather than forcing data into one mutually exclusive mechanism family, what is the
posterior over parameterizations in which mutation, migration, and selection act
together (with drift always present), and what mechanism-activation probabilities follow?

## 2. Generative model

The operator order is fixed and documented: **mutation -> migration -> selection ->
drift**.

```text
p_mut = p(1-v) + (1-p)u
p_mig = (1-m)p_mut + m q
p_sel = p_mig(1+s) / (1+s p_mig)
X_{t+1} | X_t ~ Binomial(M, p_sel)
```

The kernel is numerically identical to the legacy combined kernel (bridge test in
`tests/test_models_combined.py`). The full generative model rationale is in
`combined_mechanism_model.md`.

## 3. Likelihood and posterior

The same exact forward filter and binomial observation model as the family comparison
are used. The prior is equal over the fixed combined grid (125 parameterizations from
5 x 5 x 5 selection/mutation/migration values). The posterior is normalized over that
grid.

Derived diagnostics: marginal activation probabilities for mutation, migration, and
selection; the all-off posterior; posterior entropy and effective parameterization
count; the maximum-posterior parameterization.

## 4. Honest caveats

- Activation probabilities **inherit the grid composition**: each mechanism is active in
  4/5 of the values on its axis, so the equal-grid prior is not an equal activation
  prior. This is reported as a warning with every result and is not a calibrated
  mechanism frequency.
- Drift is always in the kernel and has no separate activation posterior.
- Marginal activation probabilities do not identify a sole cause; mechanisms are
  confounded (selection vs migration, mutation vs selection, and so on).
- The combined grid at `M = 100` is expensive: 125 parameterizations x matrix powers per
  analysis.

## 5. Assumptions

1. Haploid `M = N`, fixed population size, fixed external source.
2. The operator order above; a different order is a different model.
3. Constant, frequency-independent selection.
4. Binomial observations, conditionally independent given the latent trajectory.
5. Fixed grid and equal grid prior.

## 6. Limitations and invalidation

- A posterior over a grid is not evidence that the true parameterization is in the grid.
- Do not present activation probabilities as biological mechanism frequencies.
- Do not reuse the initial observation as a likelihood observation.
- Results are invalid if the operator order, ploidy, sampling model, or source
  assumptions are violated without disclosure.
