# Methodology: Unified combined-mechanism evolutionary model

- **Status:** draft for review (Phase 1 foundation)
- **Owner:** EvoProbe engine
- **Phase:** 1, Science Core Stabilization
- **Related code:** `backend/src/evoprobe/simulation/combined.py`,
  `backend/src/evoprobe/simulation/initial_state.py`,
  `backend/src/evoprobe/inference/combined.py`,
  `backend/src/evoprobe/adaptive_sampling/combined_eig.py`
- **Related tests:** `backend/tests/test_combined_model.py`,
  `backend/tests/test_combined_inference.py`,
  `backend/tests/test_combined_validation.py`
- **Model version:** `combined_mechanism-0.1`
- **Baseline:** `wright_fisher-0.1`, with standalone operator conventions preserved

## 1. Biological question

How can a single evolutionary model represent several mechanisms acting together, rather
than forcing data into a collection of mutually exclusive mechanism classifiers? The model
must distinguish:

1. **Standing variation** as an initial-state condition at the start of the analysis window.
2. **Mutation**, **migration**, and **drift** as evolutionary processes.
3. **Selection** as an additional evolutionary force.

The central scientific contribution is the unified generative model. A posterior over
mechanism activity is a diagnostic of what the data can distinguish, not a claim that every
mechanism is identifiable in every dataset.

## 2. Generative model and parameters

The latent state is the focal allele-copy count `X_t` in a haploid population of known size
`M`, so `M = N` allele copies. Generations are discrete and non-overlapping. The combined
operator is applied before finite-population sampling. Selection is applied to the expected
frequency after mutation and migration, and drift is the final binomial resampling step.

| Symbol | Meaning | Units | Range / note |
|--------|---------|-------|--------------|
| `N` | population size | individuals | `N > 0` |
| `M` | allele-copy count, `M = N` | copies | haploid foundation |
| `X_t` | focal allele copies at generation `t` | copies | integer `0..M` |
| `p_t` | focal frequency `X_t / M` | dimensionless | `[0, 1]` |
| `u` | forward mutation rate, reference -> focal | per generation | `[0, 1]` |
| `v` | backward mutation rate, focal -> reference | per generation | `[0, 1]` |
| `m` | migration/gene-flow fraction | per generation | `[0, 1]` |
| `q` | source focal-allele frequency | dimensionless | `[0, 1]` |
| `s` | selection coefficient of focal allele | per generation | `s > -1` |
| `t` | generation index | generations | non-overlapping |

### Operator order

The fixed operator order is:

```text
mutation -> migration -> selection -> drift
```

For focal frequency `p = X_t / M`:

```text
p_mut = p(1 - v) + (1 - p)u
p_mig = (1 - m)p_mut + m q
p_sel = p_mig (1 + s) / (1 + s p_mig)
X_{t+1} | X_t ~ Binomial(M, p_sel)
```

Selection uses relative fitness `w_focal = 1 + s` and `w_reference = 1`. The order is a
model assumption, not an estimable quantity in this foundation. A different order defines a
different generative model and must be documented as such rather than compared silently.
The same function is used by simulation, inference and adaptive-sampling prediction.
The one-step transition probability is

```text
P(X_{t+1} = j | X_t = i) = C(M, j) p_sel^j (1 - p_sel)^(M - j).
```

### Standing variation as an initial-state condition

Standing variation is not an operator in the transition kernel. It is represented by a
distribution over the latent focal-copy count at the beginning of the analysis window:

```text
X_{t0} ~ InitialStateDistribution
```

For a later analysis-window start, the caller supplies the initial generation `t0` and an
initial-state distribution. When an initial sample is observed, the foundation supports a
Beta-Binomial initial-state prior:

```text
p ~ Beta(alpha + x0, beta + n0 - x0)
X_{t0} | x0, n0 ~ Beta-Binomial(M, alpha + x0, beta + n0 - x0)
```

where `x0/n0` is the observed initial focal frequency and `(alpha, beta)` is a documented
pre-sample Beta prior. This preserves observation uncertainty and avoids treating the
observed initial count as the exact latent population count. The initial state is not
updated as if it were caused by selection, mutation or migration within the window.

### Disabling mechanisms

Every process can be disabled by setting its parameter to the neutral value:

- mutation off: `u = v = 0`
- migration off: `m = 0`
- selection off: `s = 0`

Drift is always present in the finite-population kernel because it is the final binomial
resampling step. "Drift only" therefore means `u = v = m = s = 0`.

## 3. Likelihood and inference foundation

Observations are sampled focal counts, not latent population counts:

```text
Y_t | X_t ~ Binomial(n_t, X_t / M)
```

The likelihood for one combined parameterization is computed with a scaled forward filter
over states `0..M`, starting from the initial-state distribution at generation `t0`. Log
probabilities are accumulated in log space. The combined inference foundation evaluates a
fixed, pre-registered grid of parameterizations and normalizes posterior weights over that
grid. It reports:

- posterior mass for mutation, migration and selection being active;
- posterior mass for the all-neutral/all-off combination;
- posterior entropy and effective number of parameterizations;
- maximum parameterization posterior;
- initial-state mean, variance, boundary mass and polymorphism probability.

Drift is always in the kernel and is therefore not assigned a separate binary "active"
posterior. Standing variation is an initial-state diagnostic, not a process-activation
posterior.

## 4. Priors and justification

The Phase 1 combined foundation uses a pre-registered fixed grid and an equal prior over
unique parameterizations unless a caller supplies an explicit normalized prior. This is a
transparent placeholder for later hierarchical priors, not a claim of calibrated
mechanism-frequency inference. An optional mechanism-activation prior
(`combined_mechanism_prior`) gives each of mutation, migration and selection an explicit
activation probability and distributes mass equally within each activation pattern. This
prevents the number of grid values per process from silently inflating its prior activation
probability. Grids and priors must be documented before validation and must not be chosen
from observed outcomes.

Phase 1 reports the primary equal-parameterization analysis and a clearly labelled
post-hoc mechanism-activation prior-sensitivity analysis. The sensitivity analysis is not
used to replace or tune the primary result after seeing it.

The initial-state Beta prior uses `alpha = beta = 1` by default, corresponding to a uniform
pre-sample frequency prior. Callers may supply a different documented prior. The initial
observation is used to form the initial-state distribution; it must not also be reused as a
likelihood observation at the same generation.

## 5. Assumptions (explicit, numbered)

1. The organism is haploid and `M = N`; ploidy is explicit.
2. The population is a single focal population with a fixed external migration source.
3. Generations are discrete and non-overlapping; population size is constant.
4. Mutation, migration, selection and drift use the operator order above.
5. Selection is constant, frequency-independent haploid viability selection.
6. Mutation is a recurrent two-class focal/reference process.
7. Migration is one-way allele-pool mixing from an infinite fixed source.
8. Drift is ideal Wright-Fisher binomial resampling with variance-effective size `M`.
9. The initial state can be a point mass or a distribution; observed initial frequencies
   carry sampling uncertainty.
10. Observations are binomial samples conditional on the latent state.
11. Parameter grids and priors are fixed before evaluation.
12. All validation data are synthetic and carry a synthetic provenance label.

## 6. Identifiability and failure modes

The model can represent coexistence. It does not follow that coexistence is identifiable.

- **Mutation versus standing variation.** An allele already present at the window start can
  rise without recurrent mutation. Mutation-generated and standing-variation trajectories
  can be similar when the initial state is uncertain.
- **Selection versus migration.** Migration from a high-frequency source and positive
  selection can both produce a rising focal allele.
- **Selection versus drift.** With small `M`, short series, or weak `|s|`, drift can mimic
  directional selection.
- **Mutation versus migration.** Recurrent mutation toward a focal state and migration from
  a high-frequency source both push frequencies toward an equilibrium-like value.
- **Drift-only data.** Weak process signals may leave posterior mass spread across many
  parameterizations; this must be reported, not hidden by a single best-model label.
- **Grid resolution.** A true parameter between grid values may not be recovered exactly;
  credible sets and posterior mass near the truth are more meaningful than point hits.
- **Initial-state dependence.** If the initial frequency is observed with high uncertainty,
  standing variation and within-window processes are confounded.
- **Boundary states.** Loss or fixation can erase process information.
- **Model misspecification.** Real populations may violate constant size, haploidy, fixed
  source frequency, or independent binomial sampling.

No claim is made that the combined model recovers all four conceptual mechanisms from every
dataset. The inference engine must be allowed to return broad posteriors and explicit
non-identifiability diagnostics.

## 7. Falsification / invalidation

Use of the combined model is invalidated or inappropriate when:

- the organism/ploidy or population-size convention is unknown or violated;
- migration is not one-way or the source frequency is not approximately fixed;
- selection is frequency-dependent, fluctuating, or dominance cannot be ignored;
- mutation creates distinct alleles rather than two-class state changes;
- the initial state cannot be specified or observed with meaningful uncertainty;
- the observation model is not approximately binomial;
- validation shows posterior calibration or false-positive behavior inconsistent with the
  pre-registered criteria; or
- results are presented as empirical biological evidence rather than synthetic method
  validation.

## 8. Validation cases

Phase 1 pre-registers controlled synthetic scenarios in
`research/validation/phase1_combined_manifest.md`:

- mutation + drift;
- standing variation + selection;
- mutation + migration + drift;
- standing variation + mutation + migration + selection + drift (all conceptual components);
- individual mechanisms disabled;
- confounded selection-versus-migration and standing-variation-versus-mutation settings.

Every scenario records its true generating parameters, seed, initial-state construction,
observation schedule and provenance. Validation reports parameter recovery, interval
coverage/calibration, false-positive rates for disabled mechanisms, and identifiability
diagnostics. Synthetic validation results are method evidence only. The exact Phase 1
outputs and interpretation are in `research/validation/phase1_combined_results.md`, with
machine-readable JSON alongside it.

## 9. Provenance and uncertainty

All combined-model outputs are labelled `synthetic` until a separate real-data protocol is
approved. Every result carries seed, configuration, model version and code version. Posterior
uncertainty is reported as full posterior weights, mechanism probabilities, entropy,
effective parameterization count and initial-state uncertainty. No point estimate is
presented without the corresponding posterior/identifiability context.
