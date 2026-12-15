# EvoProbe Backend

Scientific backend for EvoProbe. Python 3.11+ with FastAPI.

All scientific computation (simulation, inference, expected information gain, and future
budget optimization) lives here. The frontend must never recompute these quantities.

## Status

MVP synthetic demonstration. Implemented:

- Seeded haploid Wright-Fisher simulation for drift, selection, mutation, and migration.
- Binomial observation sampling.
- Forward-filter model likelihoods with fixed parameter grids.
- Bayesian model comparison over the four standalone model families.
- Exact expected information gain for configured future sampling times.
- The `/health`, `/api/v1/meta`, and `POST /api/v1/demo/analyze` endpoints.

Sequencing-cost/budget optimization and fixed-versus-adaptive comparison are not yet
implemented. Results are synthetic and have not been validated on real data.

## Layout

```text
backend/
├── pyproject.toml
├── src/evoprobe/
│   ├── core/              # provenance, deterministic seeding, shared contracts
│   ├── data/              # canonical dataset schema and integrity-checked registry
│   ├── models/            # transition kernels and fixed parameter grids
│   ├── inference/         # filter, model comparison, diagnostics, dataset analysis
│   ├── sampling/          # exact expected information gain and recommendation
│   ├── simulation/        # drift, selection, mutation, migration
│   ├── adaptive_sampling/ # exact EIG and candidate recommendation
│   └── api/               # FastAPI transport layer
└── tests/                 # unit, property-based, API tests
```

## Commands

```bash
uv sync --extra dev        # install runtime + dev dependencies
uv run pytest              # run tests
uv run ruff check .        # lint
uv run mypy                # typecheck (strict, src only)
uv run uvicorn evoprobe.api.main:app --reload
```

Scientific dependencies (`pymc`, `arviz`, `scipy`) remain available behind the
`inference` extra for planned inference work; the current MVP uses the fixed-grid
forward-filter implementation.
