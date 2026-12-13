# Product Requirements Guidelines

Author from the product perspective — *what* and *why*, never *how* — for the agent that designs
against it.

## The fields of a requirement

- `statement` — the user story, one sentence: **As a** \<role\>, **I want** \<capability\>,
  **so that** \<benefit\>.
- `input` — the data that arrives, named: a short phrase.
- `logic` — the rule, at most 40 words. Every qualifier, range and precedence goes here, once.
- `measurable_output` — a short phrase a test can assert; it does not restate the criteria.
- `acceptance_criteria` — one EARS sentence each, restating one clause of the ask.
- `existing_surfaces` — Lorekeeper component or route ids, copied: at most three, only those the
  requirement changes. One that changes more is split, never truncated.
- `assumption` — the resolution you took where the ask was silent, one sentence.

## Acceptance criteria in EARS notation

One sentence, one obligation each:

- **WHEN** \<event\> **THE** \<entity\> **SHALL** \<response\>
- **IF** \<precondition\> **THEN THE** \<entity\> **SHALL** \<response\>
- **WHILE** \<state\> **THE** \<entity\> **SHALL** \<response\>

Measurable, stripped of every qualifier already stated in `logic`.

## Unhappy paths

An unhappy path the ask names — invalid input, an empty or boundary state, an error response — is a
criterion of its own. A criterion no clause supports is an assumption: at most one per requirement,
its text starts `Assumed:`, and it never states a number the ask does not state.

## Non-functional requirements

Where the ask states them, write performance, security, privacy, accessibility and observability as
criteria with numbers in them, the ask's own ("answers within 200 ms for up to 1,000 reviews"), not
as adjectives.

## Rules

- No implementation detail: no endpoint, framework, library or schema.
- One requirement per outcome the ask names; what it does not name is out of scope.
- An outcome names its producer only when it is `not today` or another system's; one today's
  system cannot produce is a requirement on that system, never `Assumed:`. A late or absent
  answer is an outcome with a producer like any other.
- No user-interface requirement unless the ask names a screen, a message text or a page.
