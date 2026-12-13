# Design Document

## Overview

Reviews are added to the existing catalog service in the two layers it already has: pure helpers in
`app/store.py` hold the data and compute the average, and two routes in `app/main.py` validate input
with Pydantic and map outcomes onto the status codes the service already uses (`201`, `200`, `404`,
`422`). Nothing existing changes signature or behaviour, so the blast radius is empty; the one decision
that spans the stories is that validation lives at the boundary, which keeps the store layer free of
HTTP and testable without a client.

```mermaid
flowchart TD
    Client --> POST["POST /products/{id}/reviews"]
    Client --> GET["GET /products/{id}/reviews"]
    POST --> Create[ReviewCreate validates rating and comment]
    Create --> Add["store.add_review()"]
    POST --> Exists["store.get_product()"]
    GET --> Exists
    GET --> List["store.list_reviews()"]
    GET --> Avg["store.average_rating()"]
    Add --> Reviews[(_REVIEWS)]
    List --> Reviews
    Avg --> Reviews
```

## Requirements coverage summary

| Requirement | Stories |
| --- | --- |
| 1 | S1, S2 |
| 2 | S1, S3 |
| 3 | S2 |
| 4 | S1, S3 |

## Stories

### S1: Hold reviews and compute the average in the store layer

**Requirements:** 1, 2, 4

**Depends on:** none

Add to `app/store.py`, beside `_PRODUCTS` and `get_product`:

- `@dataclass Review` with `product_id: str`, `rating: int`, `comment: str`, `created_at: datetime`.
- `_REVIEWS: dict[str, list[Review]] = {}`.
- `add_review(product_id: str, rating: int, comment: str) -> Review` — append, never replace, `created_at=datetime.now(UTC)`, return the record.
- `list_reviews(product_id: str) -> list[Review]` — reversed insertion order, `[]` for an unknown or unreviewed product, no mutation of the stored list.
- `average_rating(product_id: str) -> float | None` — `round(mean(ratings), 1)`, `None` when there is no review.
- `_reset_reviews() -> None` — clear `_REVIEWS`, for tests.

No HTTP, no validation and no exception in this file: the route layer has already rejected bad input, and an unknown product is the route's `404`. Do not touch `get_product`.

**Integration points:**

| Service | API | Direction | Evidence |
| --- | --- | --- | --- |
| catalog | `app.store.get_product(product_id)` | pull | catalog@main::app.store.get_product |

**Writes under:**

- app/store.py
- tests/test_store.py

**Test plan:**

1. `add_review` twice for one product; `list_reviews` returns both, most recent first.
2. `average_rating` of 4, 5, 5 is 4.7.
3. `average_rating` of an unreviewed product is `None`, and `list_reviews` is `[]`.
4. `add_review` from 8 threads for one product stores 8 reviews.
5. `list_reviews` output mutated by the caller leaves the stored list unchanged.

**Measurable done:** The five store tests pass and `app/store.py` imports nothing from `fastapi`.

### S2: Validate and store a submitted review

**Requirements:** 1, 3

**Depends on:** S1

Add to `app/main.py`:

- `ReviewCreate(BaseModel)` with `rating: int = Field(ge=1, le=5, strict=True)` and `comment: str = Field(min_length=1, max_length=1000)`, plus a `comment` `field_validator` returning the trimmed value and raising `ValueError` when it is blank.
- `ReviewOut(BaseModel)` with `product_id`, `rating`, `comment`.
- `create_review(product_id: str, body: ReviewCreate) -> ReviewOut` on `@app.post("/products/{product_id}/reviews", status_code=201)`: `404 {"detail": "Product not found"}` when `get_product` returns `None`, checked before `add_review`; otherwise `add_review` and return `ReviewOut`.

Pydantic reports every failing field in one `422`, which is R3 without aggregation code of our own. Follow the `404` shape of `get_one_product`.

**Integration points:**

| Service | API | Direction | Evidence |
| --- | --- | --- | --- |
| catalog | `POST /products/{product_id}/reviews` | push | catalog@main::app.main.create_product |
| catalog | `app.store.add_review(product_id, rating, comment)` | push | catalog@main::app.store.get_product |

**Writes under:**

- app/main.py
- tests/test_submit_review.py

**Test plan:**

1. A valid submission returns `201` and the trimmed comment.
2. `rating` of 0, 6, 4.5 and `"4"` each return `422` naming `rating`.
3. A blank, whitespace-only or 1001-character comment returns `422` naming `comment`.
4. A submission invalid in both fields names both in one `422`.
5. A submission for an unknown product returns `404` and stores nothing.

**Measurable done:** The five route tests pass and no `422` path reaches `add_review`.

### S3: Serve a product's reviews with its average

**Requirements:** 2, 4

**Depends on:** S1

Add to `app/main.py`:

- `ProductReviewsOut(BaseModel)` with `product_id: str`, `reviews: list[ReviewOut]`, `average_rating: float | None`.
- `get_reviews(product_id: str) -> ProductReviewsOut` on `@app.get("/products/{product_id}/reviews")`: `404 {"detail": "Product not found"}` when `get_product` returns `None`, no review data in that body; otherwise build the payload from `list_reviews` and `average_rating`.

`average_rating` serialises as JSON `null` for an unreviewed product, which is R2.3.

**Integration points:**

| Service | API | Direction | Evidence |
| --- | --- | --- | --- |
| catalog | `GET /products/{product_id}/reviews` | pull | catalog@main::app.main.get_one_product |

**Writes under:**

- app/main.py
- tests/test_read_reviews.py

**Test plan:**

1. Two submitted reviews are returned most-recent-first with `average_rating` set.
2. An unreviewed product returns `[]` and `average_rating: null`.
3. An unknown product returns `404` with no review data.
4. A read of 1000 seeded reviews answers within 200 ms.

**Measurable done:** The four route tests pass and the read route touches no store helper but the three named.

## Blast radius

**Changed:** none (purely additive)

**Traced:**

- catalog@main::app.store.get_product
- catalog@main::app.main.get_one_product
- catalog@main::app.main.create_product

**Impacts:** none

**Summary:** `get_file_components` on `app/store.py` and `app/main.py` listed what exists; `trace_dependencies` upstream on the three ids above reached callers inside this repository only, and no other service reaches either file. Every id keeps its signature, response shape and behaviour — the helpers and routes are added beside them — so `blast_radius` records an empty `changed`, the three traced ids and no impact.

## Guidance

**Queries:**

- search_docs: design document template
- search_code: app.main.create_product
- trace_dependencies: catalog@main::app.store.get_product

**Sources:**

- standards@main::docs.templates.design
- catalog@main::app.main.create_product

**Fallback:** not used

**Summary:** the house template asks for one section per story with its integration points cited by component id, validation at the API boundary, and the status codes the service already returns.
