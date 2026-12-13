# Phase 1b Calibration and Held-Out Scenario Matrix

- **Status:** proposed for review only; not executed
- **Provenance:** synthetic
- **Purpose:** prior calibration followed by a one-time held-out validation
- **Model:** `combined_mechanism-0.1`, unchanged kernel and fixed inference grid
- **Separation rule:** calibration scenarios may select a prior; held-out scenarios may only
  evaluate the frozen selected prior

## 1. Fixed Model Contract

Every scenario uses the existing combined kernel:

```text
p_mut = p(1 - v) + (1 - p)u
p_mig = (1 - m)p_mut + m q
p_sel = p_mig(1 + s) / (1 + s p_mig)
X_{t+1} | X_t ~ Binomial(M, p_sel)
```

- `M = N` haploid allele copies; drift is always present.
- Standing variation is an initial-state distribution, not a transition process.
- The inference grid is unchanged: selection `{-0.03,-0.01,0,0.01,0.03}`; mutation
  `{(0,0),(0.01,0.01),(0.02,0.02),(0.01,0),(0,0.01)}`; migration
  `{(0,0),(0.05,0.2),(0.05,0.8),(0.1,0.2),(0.1,0.8)}`, with `q=0` when `m=0`.
- Simulation, inference, and EIG use the same operator functions and transition matrix.
  Phase 1b may change only prior weights.

## 2. Activation Pattern Definition

The activation pattern is `(z_mut, z_mig, z_sel)`, read left to right:

- `1` means the generating parameter is non-neutral;
- `0` means the generating parameter is at its neutral value.

| Pattern | Mutation | Migration | Selection | Active count |
|---------|----------|-----------|-----------|--------------|
| `000` | off | off | off | 0 |
| `100` | on | off | off | 1 |
| `010` | off | on | off | 1 |
| `001` | off | off | on | 1 |
| `110` | on | on | off | 2 |
| `101` | on | off | on | 2 |
| `011` | off | on | on | 2 |
| `111` | on | on | on | 3 |

Drift is always active. The null pattern `000` therefore means drift-only. Standing
variation is generated through the initial-state factor, never through a `z` bit.

## 3. Calibration Design

### 3.1 Calibration main factorial

| Factor | Levels |
|--------|--------|
| Activation pattern | `000,100,010,001,110,101,011,111` |
| True strength | `weak`, `strong` for non-null patterns; `none` for `000` |
| Initial state | `fixed20`: point mass `p0=0.20`; `beta30c20`: Beta(6,14), mean `0.30`, concentration `20` |
| Sample size per observation | `n=10`, `n=30` |
| Population size | `M=40` |
| Generations | `T=50` |
| Observation schedule | `t=5,10,15,20,25,30,35,40,45` |
| Baseline sample | `n0=25` at generation 0 |
| Seeds per scenario | 25 |

Strength values:

| Mechanism | Weak | Strong |
|-----------|------|--------|
| Mutation | `u=v=0.01` | `u=v=0.02` |
| Migration | `m=0.05, q=0.80` | `m=0.10, q=0.80` |
| Selection | `s=+0.01` | `s=+0.03` |

For a multi-mechanism pattern, every active mechanism uses the same strength label. The null
pattern has one strength level, not two duplicated nulls.

Expansion:

```text
7 non-null patterns * 2 strengths * 2 initial states * 2 sample sizes = 56
1 null pattern       * 1 strength  * 2 initial states * 2 sample sizes = 4
total = 60 calibration main scenarios
```

### 3.2 Calibration confounded scenarios

Seven confounded scenarios are run at both calibration sample sizes (`n=10,30`) with 25
seeds each.

| ID | True generating process | Pre-registered confounder | Initial state | Purpose |
|----|-------------------------|---------------------------|---------------|---------|
| `cal_cf_sel_mig` | `s=+0.03` | `m=0.05, q=0.80` | `fixed20` | Selection versus migration |
| `cal_cf_sel_mut` | `s=+0.03` | `u=0.01, v=0` | `fixed20` | Selection versus mutation |
| `cal_cf_mut_mig` | `u=v=0.01` | `m=0.05, q=0.80` | `fixed20` | Mutation versus migration |
| `cal_cf_standing_mut` | no process (drift) | `u=0.01, v=0` | `beta30c20` | Standing variation versus mutation |
| `cal_cf_weak_sel_drift` | `s=+0.01` | drift only | `fixed20` | Weak selection versus drift |
| `cal_cf_weak_mig_drift` | `m=0.05, q=0.40` | drift only | `fixed20` | Weak migration versus drift; `q` near `p0` |
| `cal_cf_neg_sel_drift` | `s=-0.03` | drift only | `fixed20` | Negative selection versus drift |

The "true generating process" is the known simulation truth. The confounder is an
alternative explanation whose noiseless trajectory is compared with the truth. Confounded
results are reported descriptively; they are not used to select the prior unless a
separately pre-registered safety rule is triggered.

## 4. Held-Out Validation Design

Held-out scenarios have different population size, schedule, initial states, sample sizes,
strengths, and seeds. They are not run until a prior is selected and frozen.

### 4.1 Held-out main factorial

| Factor | Levels |
|--------|--------|
| Activation pattern | same eight patterns |
| True strength | `weak`, `strong` for non-null patterns; `none` for `000` |
| Initial state | `fixed35`: point mass `p0=0.35`; `beta25c8`: Beta(2,6), mean `0.25`, concentration `8` |
| Sample size per observation | `n=15`, `n=40` |
| Population size | `M=60` |
| Generations | `T=55` |
| Observation schedule | `t=4,9,14,19,24,29,34,39,44,49` |
| Baseline sample | `n0=30` at generation 0 |
| Seeds per scenario | 30 |

Held-out strength values are deliberately off the inference grid:

| Mechanism | Weak | Strong |
|-----------|------|--------|
| Mutation | `u=v=0.015` | `u=v=0.03` |
| Migration | `m=0.075, q=0.65` | `m=0.15, q=0.85` |
| Selection | `s=+0.02` | `s=+0.04` |

The inference grid is not expanded or changed. Off-grid truths test whether the selected
prior remains calibrated under mild grid misspecification.

Expansion:

```text
60 held-out main scenarios
```

### 4.2 Held-out confounded scenarios

Seven confounded scenarios are run at both held-out sample sizes (`n=15,40`) with 30 seeds
each.

| ID | True generating process | Pre-registered confounder | Initial state | Purpose |
|----|-------------------------|---------------------------|---------------|---------|
| `held_cf_sel_mig` | `s=+0.04` | `m=0.075, q=0.85` | `fixed35` | Selection versus migration |
| `held_cf_sel_mut` | `s=+0.04` | `u=v=0.015` | `fixed35` | Selection versus mutation |
| `held_cf_mut_mig` | `u=v=0.03` | `m=0.075, q=0.85` | `fixed35` | Mutation versus migration |
| `held_cf_standing_mut` | no process (drift) | `u=0.015, v=0` | `beta25c8` | Standing variation versus mutation |
| `held_cf_weak_sel_drift` | `s=+0.02` | drift only | `fixed35` | Weak selection versus drift |
| `held_cf_weak_mig_drift` | `m=0.075, q=0.55` | drift only | `fixed35` | Weak migration versus drift |
| `held_cf_neg_sel_drift` | `s=-0.04` | drift only | `fixed35` | Negative selection versus drift |

## 5. Counts, Power, and Seeds

### 5.1 Replicate counts

| Split | Family | Scenarios | Seeds | Replicates |
|-------|--------|-----------|-------|------------|
| Calibration | main factorial | 60 | 25 | 1500 |
| Calibration | confounded | 14 | 25 | 350 |
| Calibration total | | 74 | | 1850 |
| Held-out | main factorial | 60 | 30 | 1800 |
| Held-out | confounded | 14 | 30 | 420 |
| Held-out total | | 74 | | 2220 |
| Grand total | | 148 | | 4070 |

The balanced main factorial yields, per mechanism:

| Split | Positive mechanism-trials | Negative mechanism-trials | Worst-case 95% half-width |
|-------|---------------------------|---------------------------|---------------------------|
| Calibration | 800 | 700 | positive 0.0347; negative 0.0371 |
| Held-out | 960 | 840 | positive 0.0317; negative 0.0338 |

The target was a worst-case 95% binomial half-width of at most `0.05`, which requires at
least `ceil(1.96^2 * 0.25 / 0.05^2) = 385` trials per denominator. The design exceeds this
target. Confounded scenarios are descriptive and are not claimed to have the same
per-mechanism power.

### 5.2 Seed derivation

- Calibration root seed: `20261210`.
- Held-out root seed: `20261211`.
- Replicate seed:
  `derive_seed(root, "phase1b", split, scenario_id, replicate_index)`.
- `replicate_index` is `0..24` for calibration and `0..29` for held-out.
- The replicate seed is passed to the existing simulation harness, which derives named
  streams for initial state, baseline sample, trajectory, and observations.
- No global RNG state is used.
- The held-out seed list and scenario manifest are generated and SHA-256-hashed before
  calibration begins. The held-out inference is not executed until the prior is frozen.

The seed and scenario counts are fixed in advance. There is no sequential stopping, no
optional stopping, and no seed shopping.

## 6. Scenario Identifiers

Main factorial:

```text
cal-f-{pattern}-{strength}-{initial}-n{sample_size}
held-f-{pattern}-{strength}-{initial}-n{sample_size}
```

Examples: `cal-f-101-strong-beta30c20-n30`, `held-f-000-none-fixed35-n15`.

Confounded:

```text
cal-c-{confound_id}-n{sample_size}
held-c-{confound_id}-n{sample_size}
```

The exact JSON manifest must be generated from this document and hashed before execution.
Any mismatch between this document and the generated manifest is a protocol violation.

## 7. Separation and Integrity Rules

1. Calibration data select the prior.
2. Held-out data evaluate the frozen prior exactly once.
3. Held-out outcomes are not inspected before the prior is frozen.
4. No held-out-driven change to priors, thresholds, grids, scenarios, or metrics is allowed.
5. If a technical bug is found, stop, record an amendment, fix it, and restart calibration.
   The held-out set remains locked and unexecuted.
6. If no candidate passes calibration, no prior is adopted and held-out is not used to
   rescue a candidate.
7. All scenarios, including null and unfavorable confounded cases, are reported.
