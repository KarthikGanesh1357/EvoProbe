# Diffusion-scaled parameters and population-size overrides

Status: implemented in `backend/src/evoprobe/models/scaled.py` and
`backend/src/evoprobe/inference/analysis.py`.

## 1. Question

The exact Wright-Fisher HMM is parameterized by a population size `M` and raw
per-generation rates. For an organism whose real effective size is orders of magnitude
larger than the modeled `M` (LTEE *E. coli*, `Ne ~ 10^7`), raw grids silently change
meaning: at `M = 100`, `s = 0.03` is a strong force, while the same `s` at `M = 10^7` is
negligible. Which quantity should the grid hold fixed?

## 2. Scaling

In the diffusion limit `M -> infinity`, the process depends on composite parameters:

```text
gamma = s * M,   theta_u = u * M,   theta_v = v * M,   mu = m * M
```

with source frequency `q` already dimensionless and therefore unscaled. A grid specified
in these units has the same interpretation at every `M`; converting to raw units is
`theta / M`.

Scaled grids (documented defaults): selection `gamma in {-10, -3, 3, 10}`; mutation
`(theta_u, theta_v) in {(1,1), (2,2), (1,0), (0,1)}`; migration
`(mu, q) in {(5,0.2), (5,0.8), (10,0.2), (10,0.8)}`; drift has no parameter.

## 3. What this is and is not

- The kernel remains the exact finite-`M` Wright-Fisher transition matrix; only the
  grid units change.
- At finite `M` the diffusion interpretation has error `O(1/M)`. A test verifies that
  the one-step mean and variance match the diffusion generator (`gamma p(1-p)/M`,
  `p(1-p)/M`) and that the error decreases with `M`.
- `allele_copy_count` may be overridden per analysis as an explicit modeling choice,
  recorded in the result. It is never inferred from data.
- A scaled grid may be unrepresentable at small `M` (e.g. `gamma = -10` at `M = 10`
  implies `s = -1`). Conversion raises rather than silently clipping.

## 4. Design-informed priors

For the LTEE, populations are closed by experimental design, so migration is impossible:
`LTEE_FAMILY_PRIOR` assigns it zero mass and splits the rest equally across drift,
selection, and mutation. This is a design fact declared before analysis, not a
data-driven choice, and it is recorded in every result (`comparison.family_prior`).

## 5. Assumptions

1. The diffusion scaling applies to the haploid WF model with `M = N`.
2. Grids are fixed before evaluating outcomes.
3. A population-size override is a modeling decision, not a measurement.
4. Design priors encode experimental design only, never observed data.

## 6. Limitations

- `O(1/M)` error is not negligible when `gamma` is comparable to `M`; larger `M` costs
  `O(M^3)` per matrix power.
- Scaled grids still condition all posteriors; they do not make mechanisms identifiable.
- The design prior can only remove structurally impossible mechanisms, not confounded
  ones.

## 7. What would invalidate use

- Interpreting scaled parameters as measured biological rates.
- Choosing the scale, grid, `M` override, or design prior after seeing outcomes.
- Reporting a posterior without the scale, `M`, and prior actually used.
