# tests/ — cross-system integration tests

This folder is reserved for integration and end-to-end tests that span the backend and
frontend contract.

- Backend unit and property-based tests live in `backend/tests/` (run with `uv run pytest`).
- Frontend rendering tests live next to components in `frontend/src/`.

No cross-system end-to-end suite is checked in yet. Add contract and browser-level tests
here when the backend/frontend workflow needs coverage beyond the current unit, API, and
rendering suites.
