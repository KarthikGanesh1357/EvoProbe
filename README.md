# EvoProbe

EvoProbe is a **research-oriented adaptive evolutionary surveillance platform** for
studying how competing evolutionary mechanisms can be distinguished from noisy,
time-structured genomic observations. It combines a seeded forward-time population
simulation engine, Bayesian model comparison, and expected-information-gain (EIG)
sampling recommendations in a Python/FastAPI backend with a React + TypeScript research
dashboard.

> **Current demonstration uses simulated observations.** EvoProbe is a research tool,
> not a clinical or diagnostic device. It has not been validated on real bacterial
> genomic data or for real-world outbreak response.

## Status

**MVP: synthetic surveillance demonstration.** The current implementation includes:

- Seeded haploid Wright-Fisher simulation for drift, selection, mutation, and migration.
- Binomial observation sampling from a latent allele-copy trajectory.
- Exact forward-filter likelihoods and fixed-grid Bayesian model comparison.
- Exact expected information gain for user-supplied future sampling times.
- Tie and near-tie reporting for sampling recommendations.
- A typed FastAPI endpoint returning provenance, uncertainty, warnings, assumptions, and
  reproducibility metadata.
- A React dashboard for configuring synthetic scenarios, comparing hypotheses, inspecting
  trajectories, and reviewing adaptive-sampling recommendations.
- Unit, property-based, API, and frontend rendering tests, plus GitHub Actions CI.

The backend exposes `/health`, `/api/v1/meta`, and `POST /api/v1/demo/analyze`.

## Scientific integrity

- Never fabricate findings; report negative and null results.
- Every dataset, figure, and API response carries provenance: `synthetic`, `real`, or
  `mixed`.
- Synthetic demonstrations are methodology checks, not biological evidence.
- The four mechanisms are competing statistical descriptions, not mutually exclusive
  biological truths. They are frequently confounded.
- Posteriors depend on the configured hypotheses, priors, parameter grids, observation
  model, and sampling design.
- The project reports uncertainty and warnings and must not overstate identifiability.

See [`AGENTS.md`](AGENTS.md) for the full, authoritative scientific-integrity and
engineering rules.

## Features

### Simulation

- Single-locus haploid Wright-Fisher baseline with `M = N` allele copies.
- Neutral drift.
- Haploid selection with selection coefficient `s`.
- Two-allele mutation with forward and backward rates.
- One-way migration from a fixed external source population.
- Explicit seeds and independent named random streams for reproducible latent
  trajectories and observations.

### Inference

- HMM-style forward filtering over the finite latent state space `0..M`.
- Binomial observation model for sampled allele copies.
- Fixed-grid marginal likelihoods for parameterized model families.
- Equal model-family and within-family prior weights by default.
- Posterior probabilities and log evidence for every candidate family.
- Warnings for dispersed posterior support, boundary states, and sampling ties.

### Adaptive sampling

- Exact enumeration of expected information gain for each configured future sampling
  time.
- EIG defined as mutual information between the future observation and the model-family
  label.
- Deterministic recommendation of the first candidate at maximum EIG.
- Explicit tie and near-tie tolerances.
- Unclamped EIG values, including floating-point negatives, with explanatory warnings.

### Research dashboard

- Interactive synthetic scenario configuration.
- Animated conceptual illustrations of drift, selection, mutation, and migration.
- Latent-trajectory, observation, model-posterior, and EIG visualizations.
- Plain-language posterior and sampling summaries derived from backend-returned values.
- Visible provenance, uncertainty, model version, assumptions, and limitations.
- Responsive layout and reduced-motion support.

Sequencing-cost/budget optimization and a complete fixed-versus-adaptive comparison are
planned, not yet implemented.

## Scientific workflow

1. Choose a synthetic generating hypothesis, parameters, observation schedule, sample
   size, candidate future sampling times, and random seed.
2. Simulate a latent allele-copy trajectory and draw binomial observations.
3. Compute likelihoods for each fixed-grid parameterization of every candidate model
   family using the forward filter.
4. Normalize log evidence into posterior model probabilities with the configured priors.
5. Propagate the filtered latent state forward and enumerate the predictive distribution
   at each candidate sampling time.
6. Compute EIG, flag ties/near-ties, and recommend a candidate time.
7. Return results with provenance, seed, model/code versions, warnings, assumptions, and
   the complete configuration used.
8. Display the results without recomputing scientific quantities in the frontend.

## Technology stack

| Layer | Technologies |
|-------|--------------|
| Backend | Python 3.11+, FastAPI, Pydantic, NumPy, Uvicorn |
| Backend tooling | uv, pytest, Hypothesis, Ruff, mypy |
| Frontend | React 18, TypeScript, Vite, TanStack Query, Recharts |
| Frontend testing | Vitest, Testing Library, jsdom |
| CI | GitHub Actions |

The frontend is presentation-only. Scientific calculations live in the backend.

## Project structure

```text
EvoProbe/
├── .github/workflows/ci.yml   # backend and frontend CI
├── backend/
│   ├── src/evoprobe/
│   │   ├── core/              # provenance, seeding, validation
│   │   ├── simulation/        # drift, selection, mutation, migration
│   │   ├── inference/         # forward filter and model comparison
│   │   ├── adaptive_sampling/ # exact EIG and candidate recommendation
│   │   └── api/               # FastAPI routes and typed schemas
│   ├── tests/                 # unit, property-based, API tests
│   ├── pyproject.toml
│   └── uv.lock
├── frontend/
│   ├── src/
│   │   ├── components/        # shell, results, provenance, hypothesis visuals
│   │   ├── lib/               # typed API client and hypothesis metadata
│   │   └── test/              # frontend test setup
│   ├── package.json
│   └── vite.config.ts
├── data/
│   ├── raw/                   # immutable real data; README only in this repo
│   ├── processed/             # documented derived data
│   └── synthetic/             # reproducible synthetic datasets and manifests
├── research/
│   ├── literature/
│   ├── methodology/           # model, prior, inference, and EIG notes
│   ├── validation/            # pre-registration templates
│   └── decisions/             # architecture decision records
├── tests/                     # cross-system integration tests (reserved)
├── design reference/          # visual design references
├── AGENTS.md                  # authoritative project rules
└── README.md
```

No separate `docs/` directory exists yet. Project documentation currently lives in this
README, `AGENTS.md`, component READMEs, and `research/`.

## Prerequisites

- Git
- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Node.js 22.13 or newer
- npm

## Local installation and running

Clone the repository and install each application separately.

### Backend

```bash
cd backend
uv sync --extra dev
uv run uvicorn evoprobe.api.main:app --reload
```

The API runs at `http://localhost:8000`. Interactive API documentation is available at
`http://localhost:8000/docs`.

Useful checks:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/meta
```

### Frontend

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. The frontend calls `http://localhost:8000` by default. The
backend currently allows CORS only for `http://localhost:5173` and
`http://127.0.0.1:5173`.

To point the frontend at another backend, set `VITE_API_BASE_URL` in a local, uncommitted
environment file or shell before starting Vite. Do not commit `.env` files or secrets.

### Example synthetic analysis

```bash
curl -X POST http://localhost:8000/api/v1/demo/analyze \
  -H "Content-Type: application/json" \
  -d '{"generating_hypothesis":"selection","seed":0}'
```

All omitted fields use the documented backend defaults. A complete request includes
population size, initial allele copies, generations, selection/mutation/migration
parameters, observation schedule, sample size, candidate generations, and future sample
size.

## Testing

### Backend

```bash
cd backend
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run mypy
```

The backend suite covers simulation transitions and invariants, deterministic seeding,
provenance, inference, EIG, and API contracts.

### Frontend

```bash
cd frontend
npm ci
npm run lint
npm run typecheck
npm test
npm run build
```

The frontend suite covers rendering, API-response formatting, provenance display, and
scientific-results presentation.

### Full local verification

Run backend and frontend checks above. GitHub Actions repeats backend lint, typecheck,
and tests plus frontend lint, typecheck, and tests on pushes and pull requests.

## Reproducibility and provenance

Each synthetic analysis records:

- Random seed.
- Complete validated configuration.
- Model version and backend code version.
- Provenance label (`synthetic` for the current demo).
- Warnings and scientific assumptions.
- Timestamp metadata that does not affect stochastic outputs.

The same seed, configuration, code version, and relevant dependency versions produce the
same stochastic outputs.

## Current scientific limitations

- **Simulated observations only.** The current demonstration does not use real bacterial
  genomic data and must not be described as biological evidence.
- **No real-world validation.** The platform is not validated for clinical,
  epidemiological, diagnostic, or outbreak-response use.
- **Standalone model families only.** Drift, selection, mutation, and migration are
  compared as separate models. Combined mechanisms, mixtures, and model averaging are
  not yet implemented. Standing variation is part of the project's conceptual framing but
  is not yet a separate implemented model family.
- **Confounding and weak identifiability are expected.** Different mechanisms can produce
  similar trajectories. Current diagnostics are limited to posterior spread, boundary
  states, and EIG tie warnings. Formal prior-sensitivity and Bayes-factor-stability
  analyses are not yet included.
- **Fixed grids and priors.** Posterior probabilities condition on coarse, pre-specified
  parameter grids and equal prior weights. Results are grid-dependent.
- **Simplified population model.** The MVP assumes haploidy with `M = N`, known initial
  allele-copy count, non-overlapping generations, a closed population except for the
  migration model's fixed external source, and a single locus.
- **Simplified sampling model.** Observations use a binomial sampling approximation and
  are conditionally independent given the latent trajectory. Observed counts are not
  equated with true population allele counts.
- **EIG scope.** EIG is exact only for the configured candidate times, model set, priors,
  and assumptions. It is not yet combined with sequencing costs, budget optimization, or
  an end-to-end fixed-versus-adaptive comparison.
- **Runtime bounds.** The interactive demo caps population size at 100, generations at
  120, observations at 25, and candidate sampling times at 8.
- **Numerical edge cases.** Theoretical EIG is non-negative, but finite-precision values
  may be slightly negative and are reported unclamped with a warning.
- **Presentation labels.** The dashboard's qualitative posterior labels are descriptive
  summaries, not additional statistical tests or formal identifiability decisions.

## Data governance

Raw data under `data/raw/` is immutable. Real datasets require a `PROVENANCE.md` with
source, license, version, access date, checksums, and limitations. Derived data belongs in
`data/processed/`; synthetic datasets belong in `data/synthetic/` with ground-truth
manifests. Large datasets and generated outputs are not committed.

## Roadmap

- [x] Wright-Fisher drift baseline.
- [x] Haploid selection, mutation, and migration extensions.
- [x] Fixed-grid Bayesian model comparison.
- [x] Exact EIG for candidate sampling times.
- [x] Synthetic demonstration API.
- [x] Interactive research dashboard.
- [x] Automated tests and CI.
- [ ] Fixed-versus-adaptive sampling comparison.
- [ ] Sequencing-cost and budget optimization.
- [ ] Prior-sensitivity and richer identifiability diagnostics.
- [ ] Real-data integration and separate validation protocol.

## Deployment

### Docker Compose

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- UI: `http://localhost:5173`

The backend reads `GEN_AI_API_KEY` from `backend/.env`, and agent chat sessions persist in
the `agent-state` volume. The API image includes the curated `data/` directory; the large
Dryad archive is excluded by `.dockerignore`.

### Render

`render.yaml` defines a single Docker web service that serves **both** the UI at `/` and
the API (`/api/v1/*`, `/docs`, `/health`):

1. Push the repository to GitHub.
2. In Render: **New → Blueprint**, then select the repository.
3. Set `GEN_AI_API_KEY` in the dashboard (it is marked `sync: false`).

Because the UI and API share one origin, no CORS or `VITE_API_BASE_URL` configuration is
needed; `EVOPROBE_CORS_ORIGINS` remains available for split deployments.

The Render free plan has no persistent disk, so the SQLite agent history resets on deploy
or restart. Attach a disk (paid instance) mounted at `/app/state` to persist it.

### CI/CD (GitHub Actions)

`.github/workflows/ci.yml` runs on pull requests and pushes to `main`:

| Job | What it does |
|-----|--------------|
| `secrets` | gitleaks scan of the full git history |
| `backend` | ruff, mypy, and the pytest suite (including the MCP extra) |
| `frontend` | eslint, tsc, vitest, and the production build |
| `docker` | builds both images with Buildx layer caching |
| `deploy` | on `main` only: triggers the Render deploy hook |

Deployment requires the repository secret `RENDER_DEPLOY_HOOK` (Render service →
Settings → Deploy Hook). Without it the deploy job warns and skips. The Render static
site redeploys automatically from the connected branch.

## License

No license file is currently included. Add an explicit license before distributing or
accepting external contributions if that is intended.
