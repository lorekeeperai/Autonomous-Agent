# Engineering Implementation Guidelines

These standards apply when planning or executing a spec's `tasks.md`. Turn the approved design into
small, verifiable coding steps, written for the agent that runs them.

## Shape of a good task list

- Ordered so each task builds on the last.
- Every task **small and independently verifiable**.
- Every task cites the criterion its test proves, not only the requirement
  (`_Requirements: 1.2, 3.1_`, or `R1.2, R3.1`): the ids go in `requirement_ids`, and the gate
  renders that line.
- Every `assumed` identifier is confirmed in the estate's source before code calls it.
- Coding actions only — no deploy, manual QA or ops step.
- The Overview: at most 120 words, by exception. The blast-radius summary: two sentences, or
  `additive: no existing component changed`.

## Coding standards for this project

- Python 3.14 with **full type hints** on every function.
- Validate input with **Pydantic models**, not hand-written `if` checks.
- Follow the existing layout: storage in `app/store.py`, routes in `app/main.py`, and no FastAPI or
  HTTP concern inside the store layer.
- Match the surrounding code: naming, docstrings, import order.

## Testing

- **pytest** and FastAPI's `TestClient`.
- Happy path **and** the unhappy paths the requirements name — invalid rating, empty comment, product
  with no reviews, unknown product.
- Run the whole suite after each task; fix a failure before starting the next. A failing test you
  did not cause is listed and left alone.

## Definition of done

- Every task ticked and traced to the criteria it discharges; every story left short accounted for.
- `pytest` passes and the app starts with `uvicorn app.main:app`; one test figure per repository,
  its last whole-suite run.
- No dead code, no TODO left behind, no unused dependency added.
