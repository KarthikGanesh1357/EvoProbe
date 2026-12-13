# AGENTS.md — EvoProbe Project Rules

This file is the authoritative contract for any human or AI agent contributing to
EvoProbe. Read it fully before doing any work. When rules conflict, the stricter
scientific-integrity rule wins.

---

## 1. What EvoProbe Is

EvoProbe is a **research-oriented adaptive evolutionary surveillance platform**. It
combines:

1. A configurable forward-time evolutionary simulation engine.
2. Bayesian inference over four evolutionary hypotheses.
3. An adaptive sampling algorithm driven by expected information gain (EIG).
4. Sequencing-budget optimization.
5. Fixed-versus-adaptive sampling comparison.
6. A Python/FastAPI scientific backend.
7. A React + TypeScript frontend.
8. Integration with real bacterial genomic data where suitable.
9. Reproducible synthetic datasets for controlled testing.

EvoProbe is a **research tool**, not a clinical or diagnostic device. It must never be
presented as validated for real-world outbreak response until explicitly and rigorously
demonstrated.

---

## 2. Non-Negotiable Scientific Integrity Rules

- **Never fabricate findings.** Do not invent effect sizes, posterior values, model
  evidence, benchmark numbers, or "results" of any kind.
- **Label data provenance everywhere.** Every dataset, figure, and API response must
  carry an explicit provenance label: `synthetic`, `real`, or `mixed`. UI and docs must
  make this visible.
- **Separate synthetic demonstrations from real research results.** A synthetic run is a
  demonstration of methodology, not biological evidence. Wording must reflect this
  (e.g. "synthetic demonstration," never "we discovered").
- **Do not claim all four mechanisms are identifiable.** De novo mutation, standing
  variation, migration, and drift are frequently confounded. The system must report
  identifiability diagnostics (posterior overlap, Bayes-factor stability, prior
  sensitivity) and refuse to overstate conclusions when identifiability is weak.
- **Report negative and null results.** If adaptive sampling does not beat fixed sampling
  under a scenario, say so and keep the result.
- **Pre-register evaluation criteria** for simulation experiments (metrics, scenarios,
  thresholds) before running them, and keep them in `research/validation/`.
- **No p-hacking / cherry-picking.** Report all scenarios in the manifest, not only
  favorable ones.

---

## 3. Architectural Separation of Concerns

- **All scientific/mathematical computation lives in the Python backend.** Never
  duplicate or reimplement likelihoods, priors, posterior updates, EIG calculations, or
  optimization in the frontend.
- **The frontend is presentation only.** It may format, sort, filter, and visually
  encode backend-provided values, but it must not derive scientific quantities.
- **Explicit contracts.** Backend/frontend communicate through typed, versioned API
  schemas. Scientific results include units, provenance, seed, model version, and
  uncertainty.
- **No hidden state in calculations.** Scientific functions must be pure where possible:
  same inputs + same seed → same outputs.
- **Determinism by default.** Every stochastic process accepts an explicit seed and
  records it. No reliance on global RNG state.

Suggested repository layout (target; not all created yet — see plan):

```
EvoProbe/
├── frontend/            # React + TypeScript (dashboard, visualizations, components)
├── backend/             # Python + FastAPI
│   ├── simulation/      # forward-time engine, models, configs
│   ├── inference/       # likelihoods, priors, posteriors, model comparison
│   ├── adaptive_sampling/
│   └── api/
├── data/
│   ├── raw/             # immutable, provenance-tracked real data
│   ├── processed/
│   └── synthetic/       # reproducible, with ground-truth manifests
├── research/
│   ├── literature/
│   ├── methodology/
│   └── validation/
├── tests/
├── AGENTS.md
└── README.md
```

---

## 4. Scientific Method Requirements

Every major algorithm must be documented in `research/methodology/` explaining:

1. **The biological question** it addresses.
2. **The generative model** and its parameters.
3. **The likelihood / objective** and why it is appropriate.
4. **Priors and their justification.**
5. **Assumptions** (explicit, numbered).
6. **Limitations and failure modes.**
7. **What would falsify or invalidate its use.**

### The four hypotheses (working definitions)

| Code | Hypothesis | Core idea |
|------|------------|-----------|
| `H_mutation` | De novo mutation | Novel variants arise on lineages during the surveillance window. |
| `H_standing` | Standing variation | Pre-existing polymorphism is sampled/selected, not newly generated. |
| `H_migration` | Migration / gene flow | Alleles enter from an external source population via migration. |
| `H_drift` | Genetic drift | Allele-frequency change from finite-population sampling, no selection. |

These must be implemented as **competing models** with clearly defined parameters, not
as mutually exclusive truths. Mixtures and model averaging are allowed and encouraged.

### Population and ploidy conventions

- Every simulation and inference model must declare population size, ploidy, and
  allele-copy count explicitly. The baseline must never silently assume diploidy; the
  provisional organism (E. coli) is haploid.
- Allele-copy count is `M = population_size * ploidy` (haploid: `M = N`; diploid:
  `M = 2N`). Transition and variance equations must be written in terms of `M`, and
  effective population size must state its units (allele copies vs individuals).

### Inference

- Bayesian updating: posterior ∝ likelihood × prior. Report full posteriors or credible
  intervals, not just point estimates.
- Use model comparison (Bayes factors / marginal likelihood / WAIC) **with diagnostics**,
  not single-number verdicts.
- Include **prior sensitivity analysis** and **identifiability diagnostics**.
- State when the data cannot distinguish hypotheses.

### Adaptive sampling / coordination

- Acquisition objective: **expected information gain** (mutual information between a
  candidate observation and the target hypotheses/parameters), optionally normalized by
  sequencing cost.
- Document the estimator used for EIG (e.g. Monte Carlo / nested Monte Carlo) and its
  variance.
- Theoretical EIG is non-negative, but a finite Monte Carlo estimate can be negative due
  to sampling error. Never enforce non-negativity on raw estimates and never silently
  clamp negative values; report estimator uncertainty and validate against analytically
  tractable cases.
- Budget optimization: define the objective (maximize EIG under cost), the solver
  (greedy/submodular, knapsack, ILP), and its guarantees or lack thereof.
- Comparisons of fixed vs adaptive sampling must share identical scenarios, budgets, and
  seeds for a fair test.

---

## 5. Reproducibility Rules

- **Definition:** reproducibility means identical stochastic outputs for the same seed,
  configuration, code version, and relevant dependency versions. It does not require
  identical timestamps or other metadata; metadata such as timestamps must never affect
  stochastic outputs, and tests must distinguish output reproducibility from metadata.
- Every simulation run records: seed(s), full config, code version/commit, dependency
  versions, and timestamp.
- Synthetic datasets ship with a **ground-truth manifest** (true parameters, true
  generating hypothesis) so inference can be scored.
- Raw data in `data/raw/` is immutable. Derived data goes to `data/processed/`.
- Pin dependencies (lockfiles). Document the environment.
- Provide a single command to regenerate any synthetic dataset and its figures.

---

## 6. Testing Requirements

- **Unit tests are mandatory for all mathematical calculations** (likelihoods, priors,
  posterior updates, EIG, budget optimization, simulation transitions).
- Prefer **property-based tests** for invariants (e.g. posteriors sum to 1, probabilities
  in [0,1], monotonicity, seed reproducibility).
- Validate against **known analytic results** where available (e.g. simple drift,
  closed-form Bayes updates, trivial EIG cases).
- Add **reproducibility tests**: same seed → identical output.
- Integration tests cover API contracts; frontend tests cover rendering/formatting only.
- CI must run the full test suite. No merging with failing scientific math tests.

---

## 7. Data Governance

- Real genomic data must have documented **source, license, version, and access date** in
  `data/raw/<dataset>/PROVENANCE.md`.
- Do not commit large raw datasets to git; use download scripts + checksums + manifests.
- Anonymize/handle any human-adjacent metadata per applicable policy.
- Clearly mark any scenario where real data is insufficient for identification.

---

## 8. Coding Standards

### Backend (Python)

- Type hints everywhere; format/lint with the project's configured tools.
- Scientific functions are pure and seeded; side effects isolated in API/service layers.
- Numerical care: work in log-space for probabilities; document numeric stability.
- No silent exception swallowing in scientific code.

### Frontend (React + TypeScript)

- Strict TypeScript. No `any` in scientific data paths.
- Present backend values verbatim; do not recompute science.
- Always display provenance, uncertainty, and model version alongside results.
- Accessibility and clear labeling of synthetic vs real.

### General

- Do not add comments unless they clarify non-obvious scientific reasoning.
- Small, reviewable changes with clear intent.
- Never commit secrets or API keys.

---

## 9. Workflow & Definition of Done

1. **Plan and review first.** No implementation begins until the architecture and
   development plan are reviewed and approved.
2. Every feature that computes science requires: methodology note + unit tests + docs.
3. Every result surfaced to users requires provenance + uncertainty + version metadata.
4. A change is "done" only when: tests pass, lint passes, docs updated, methodology
   note added (for algorithms), and provenance/limitations are stated.

---

## 10. Explicit Prohibitions

- Do not implement scientific algorithms in the frontend.
- Do not present synthetic demonstrations as real biological findings.
- Do not claim identifiability of all four hypotheses on any dataset.
- Do not fabricate benchmarks, metrics, or citations.
- Do not start coding the platform before the plan is reviewed.
- Do not silently change model definitions or priors without updating methodology notes
  and tests.
