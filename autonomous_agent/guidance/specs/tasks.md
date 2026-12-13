# Implementation Plan

## Overview

The plan builds the design bottom-up, so every task ends with the app importable and the suite green:
the store layer first (S1), then the request and response models, then the two routes (S2, S3). Tests
sit beside the code they cover, in `tests/`, with pytest and FastAPI's `TestClient` — the conventions
`get_one_product` and its tests already follow, read through Lorekeeper. Task 1 adds the only new
dependency (`hypothesis`, for the boundary tests). Tasks 6 and 7 were not reached; `## Unfinished`
records S3 and `## Deviations` records the one place the code differs from the design.

## Blast radius

**Changed:** none (purely additive)

**Traced:**

- catalog@main::app.store.get_product
- catalog@main::app.main.get_one_product
- catalog@main::app.main.create_product

**Impacts:** none

**Summary:** carried the design's record and re-traced it at file level: `get_file_components` on
`app/store.py` and `app/main.py`, then `trace_dependencies` upstream on the three ids above. Every task
below adds beside those components and edits none of them, so `blast_radius` keeps `changed` empty and
records no repair task.

## Tasks

- [x] 1. Add the test tooling and the reset fixture — stories none — requirements 4.3

- [x] 2. Add the `Review` record and the write helper in `app/store.py` — stories S1 — requirements 1.1, 4.2
    - depends on: 1

- [x] 3. Add the read helpers in `app/store.py` — stories S1 — requirements 2.1, 2.2, 2.3
    - depends on: 2

- [x] 4. Test the store layer (optional) — stories S1 — requirements 2.1, 2.2, 2.3, 4.2
    - depends on: 3

- [x] 5. Add the request and response models in `app/main.py` — stories S2, S3 — requirements 1.2, 1.3, 3.1, 3.2
    - depends on: 3

- [ ] 6. Add `POST /products/{product_id}/reviews` — stories S2 — requirements 1.1, 1.4, 1.5, 1.6, 3.3
    - depends on: 5

- [ ] 7. Add `GET /products/{product_id}/reviews` — stories S3 — requirements 2.1, 2.2, 2.3, 2.4, 4.1
    - depends on: 5

## Unfinished

| Story | Reason |
| --- | --- |
| S2 | Task 6 is planned and not started: the run ended after the models landed. |
| S3 | Task 7 is planned and not started: the models are in, the read route is not. |

## Deviations

| Design said | Built | Why |
| --- | --- | --- |
| `average_rating` returns `round(mean(ratings), 1)` | `round(sum / len, 1)` | `statistics.mean` returns a `Fraction` for `int` input under this Python; the rounding is identical. |

## Implementation

**Requirements:** 1.1, 1.2, 1.3, 2.1, 2.2, 2.3, 3.1, 3.2, 4.2, 4.3

**Files added:**

- tests/__init__.py
- tests/conftest.py
- tests/test_store.py (test)

**Files modified:**

- app/store.py
- app/main.py
- requirements.txt

**Test command:** `pytest -q`

## Guidance

**Queries:**

- search_docs: task list conventions definition of done
- get_file_components: app/main.py
- search_code: app.store.get_product

**Sources:**

- standards@main::docs.templates.tasks
- catalog@main::app.main.get_one_product

**Fallback:** not used

**Summary:** the house convention is one commit-sized task per step, tests beside the code they cover, and a requirement id on every task at acceptance-criterion granularity.
