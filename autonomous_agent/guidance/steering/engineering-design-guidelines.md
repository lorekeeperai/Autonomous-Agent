# Engineering Design Guidelines

These standards apply when authoring a spec's `design.md`. Turn the approved requirements into a
buildable design, for the agent that implements it.

## Respect the existing architecture

- This is a **Python 3.14 + FastAPI** service. Reuse its patterns: routes in `app/main.py`, data access
  in `app/store.py`, in-memory storage for the demo.
- Add no framework, database or dependency unless a requirement demands it. Standard library first,
  then what is already here.

## Model data explicitly

- Request and response schemas are **Pydantic models**, validated at the API boundary, never deep in
  the logic.
- Precise types and constraints (`Field(ge=1, le=5)` for a rating), so invalid input is rejected
  structurally.

## Design the API to convention

- RESTful, resource-oriented routes (`/products/{id}/reviews`).
- The status codes this service already returns: `201` create, `200` read, `404` missing, `422`
  invalid.
- Response shapes consistent with the endpoints that exist.

## Make error handling part of the design

Every unhappy-path requirement gets a named behaviour and a status code in the story that builds it.
Invalid input never reaches the data layer.

## Keep it simple and testable

- Pure functions, separated concerns: the store layer is unit-testable without HTTP.
- YAGNI: nothing speculative.
- Every outcome of the requirements has a story producing it in the running system.

## What each field carries

- `description` — the boundary contract: routes, shapes, state names, limits, error codes, files
  and exported signatures the story adds; no code bodies. An existing identifier is named only when
  its body was read in this run, else it goes in `assumed` with a question, and a
  fallback when the contract depends on it.
- `test_plan` — one line per item, at most six behaviours, each naming its criterion.
- `measurable_done` — the behaviour that settles it; never a build or test command.
- A decision that spans stories, and its trade-off, belongs in the Overview.
