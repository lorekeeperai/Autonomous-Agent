# Requirements Document

## Introduction

Customers may leave a star rating and a comment on an existing product; any visitor may read a
product's reviews with its average rating. Reviews live in the catalog service beside the product
data, in memory, so no store and no dependency is added. The ratings scale (integer 1-5) and the
comment bound (1-1000 characters after trimming) come from the ask; the identity of the reviewer does
not, and R1's assumption records what was taken instead. Editing, deleting, moderating, sorting and
paginating reviews are out of scope, and review data is not expected to survive a restart.

## Requirements

### Requirement 1: Submit a product review

**Statement:** As a customer I want to leave a rating and a comment on a product so that other shoppers can see my experience.

**Input:** `product_id` from the path; `rating` and `comment` in the JSON body.

**Logic:** Trim `comment`; accept the review when the product exists, `rating` is an integer 1-5 and the trimmed `comment` is 1-1000 characters; store it against the product, appending, never replacing; otherwise store nothing.

**Measurable output:** The stored review, echoing `product_id`, `rating` and the trimmed `comment`.

**Acceptance criteria:**

- **1.1** WHEN a customer submits a valid review for an existing product THE catalog service SHALL store it and return the stored review.
- **1.2** THE catalog service SHALL accept `rating` only when it is an integer 1-5.
- **1.3** THE catalog service SHALL accept `comment` only when it is 1-1000 characters after trimming.
- **1.4** IF `rating` is invalid THEN THE catalog service SHALL reject the submission, store nothing and name `rating`.
- **1.5** IF `comment` is invalid THEN THE catalog service SHALL reject the submission, store nothing and name `comment`.
- **1.6** IF `product_id` matches no product THEN THE catalog service SHALL reject the submission and store nothing.

**Existing surfaces:**

- catalog@main::app.store.get_product
- catalog@main::app.main.create_product

**Assumption:** The request carries no identity, so a customer may submit any number of reviews for a product. One-review-per-customer was not asked for and is not enforced.

### Requirement 2: Read a product's reviews and its average rating

**Statement:** As a shopper I want a product's reviews and its average rating so that I can judge the product before buying.

**Input:** `product_id` from the path.

**Logic:** Return the product's reviews most-recent-first with the mean of their ratings rounded to one decimal place; return an empty list and no average when the product has none.

**Measurable output:** The reviews, each with `rating` and `comment`, and `average_rating` or no value.

**Acceptance criteria:**

- **2.1** WHEN a shopper reads an existing product's reviews THE catalog service SHALL return every review for it, most-recent-first.
- **2.2** WHEN at least one review exists THE catalog service SHALL return the mean rating rounded to one decimal place: 4, 5, 5 yields 4.7.
- **2.3** WHERE a product has no review THE catalog service SHALL return an empty list and no average.
- **2.4** IF `product_id` matches no product THEN THE catalog service SHALL return not-found and no review data.

**Existing surfaces:**

- catalog@main::app.main.get_one_product
- catalog@main::app.store.get_product

### Requirement 3: Name every field that failed validation

**Statement:** As a customer I want every invalid field named in one response so that I can correct the submission once.

**Input:** A submission with one or more invalid fields.

**Logic:** Validate `rating` and `comment` together and report every field that failed, in the existing service's validation-error shape; a missing field is an invalid field.

**Measurable output:** One validation error naming exactly the fields that failed.

**Acceptance criteria:**

- **3.1** IF a submission breaks two or more constraints THEN THE catalog service SHALL name every field that failed in one response.
- **3.2** IF `rating` or `comment` is absent THEN THE catalog service SHALL name the absent field.
- **3.3** WHEN THE catalog service rejects a submission THE catalog service SHALL leave the stored reviews unchanged.

**Existing surfaces:**

- catalog@main::app.main.create_product

### Requirement 4: Stay responsive and lose no review

**Statement:** As a shopper I want reviews to load quickly and never go missing so that the page is trustworthy under load.

**Input:** Concurrent reads and submissions for one product.

**Logic:** Reads are served from memory; submissions append, so no concurrent submission overwrites another; the average is computed over the reviews stored at the time of the read.

**Measurable output:** Response time, and the stored review count after concurrent submissions.

**Acceptance criteria:**

- **4.1** WHILE up to 50 requests are in flight THE catalog service SHALL answer a read of up to 1000 reviews within 200 ms for 95% of reads.
- **4.2** WHEN reviews are submitted concurrently for one product THE catalog service SHALL store each one.
- **4.3** WHEN THE catalog service restarts THE catalog service SHALL hold no review.

**Existing surfaces:**

- catalog@main::app.store.get_product

**Assumption:** In-memory storage was read from the existing store rather than asked for, so 4.3 states the consequence instead of requiring persistence.

## Guidance

**Queries:**

- search_docs: requirements template EARS
- search_spaces: engineering standards
- search_code: app.store.get_product

**Sources:**

- standards@main::docs.templates.requirements
- catalog@main::app.store.get_product

**Fallback:** not used

**Summary:** the house template numbers acceptance criteria per requirement in EARS form, one sentence each, and requires a Lorekeeper id for every claim about code that already exists.
