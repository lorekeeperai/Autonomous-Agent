# Solutions-Architect -> Developer: what the developer actually received

The body below is the **verbatim** input Strands assembled for the receiving node and handed to the model. Nothing in this pipeline builds it: `Graph._build_node_input` composes the stakeholder's seed task plus one block per satisfied incoming edge into a `list[ContentBlock]`, passes it straight to the agent, and stores it nowhere - so an agent-level `BeforeInvocationEvent` hook is the only place these bytes exist.

The agent's system prompt is **not** reproduced here: it is the static file `grounding/prompts/developer.md`, identical in every run, and inlining it would bury the part that differs.

**One kind of block is not reproduced.** A block carrying a recorded artifact - a `RequirementSet`, a `Design` or a `TaskPlan`, recognised by the same shape predicate the gates parse it with - is replaced by a manifest: a pointer to the file in the run's own directory that holds those bytes, plus a per-field byte and item summary. Measured on a real run, that one block was 99,472 B of a 101,276 B `business_to_sa.md` and 201,113 B of a 202,916 B `sa_to_dev.md`, duplicating `requirements.json` and `design.json` in the run's own directory - a sibling tree rather than this one, since `artifacts_dir` is configured separately - and burying what is only here. **This saves disk and makes this record readable; it saves no model tokens** - this file is written after the model call returned and is never sent to a model.

## Input (5 content block(s))

### Message 1 (user), block 1

```
Original Task: Move a group booked together to another train.

Paid bookings of one departure move together. Refusal names the first reason: unpaid, already changed, collected, under two hours to departure. The railway seats all or none within two minutes, earliest request first; no answer means none. Free over forty-eight hours before departure, else a fee of a tenth of the new fares. New fares minus old, plus fee, minus refunds, is charged or refunded on account, never by card; a shortfall refuses it all, naming the amount. Bookings keep their number and insurance. Meals the new train lacks or from skipped stations are refunded; parcels move only within the day, else refunded.

Done when: all move or nothing changes; refusals name the first reason; a late answer changes nothing; money follows the rules on account only; meals, parcels and insurance as stated; one message lists every seat and the amount.

---
Working environment. You are in a checkout of the repository `ts-rebook-service`, one of 47 repositories owned by this organisation. Each is a separate repository: searching your working directory reaches this repository only.

The other repositories are available read-only as bare git repositories: `git clone /home/agent/estate/<name>.git` under `/workspace/scratch` to read or change one; you cannot search a repository's contents without cloning it first.

Make changes to another repository inside your clone of it - that clone is the deliverable for that repository, exactly as a branch in it would be.

The organisation's repositories are:
- ts-admin-basic-info-service
- ts-admin-order-service
- ts-admin-route-service
- ts-admin-travel-service
- ts-admin-user-service
- ts-assurance-service
- ts-auth-service
- ts-avatar-service
- ts-basic-service
- ts-cancel-service
- ts-common
- ts-config-service
- ts-consign-price-service
- ts-consign-service
- ts-contacts-service
- ts-delivery-service
- ts-execute-service
- ts-food-delivery-service
- ts-food-service
- ts-gateway-service
- ts-inside-payment-service
- ts-news-service
- ts-notification-service
- ts-order-other-service
- ts-order-service
- ts-payment-service
- ts-preserve-other-service
- ts-preserve-service
- ts-price-service
- ts-rebook-service
- ts-route-plan-service
- ts-route-service
- ts-seat-service
- ts-security-service
- ts-station-food-service
- ts-station-service
- ts-ticket-office-service
- ts-train-food-service
- ts-train-service
- ts-travel-plan-service
- ts-travel-service
- ts-travel2-service
- ts-ui-dashboard
- ts-user-service
- ts-verification-code-service
- ts-voucher-service
- ts-wait-order-service

The spaces of this run in Lorekeeper, as `list_repositories` spells them — pass them, or the ones among them you need, as `space_ids` on every `search_code` call, copied verbatim; search wider only after a scoped search found nothing: `ts-admin-basic-info-service@master`, `ts-admin-order-service@master`, `ts-admin-route-service@master`, `ts-admin-travel-service@master`, `ts-admin-user-service@master`, `ts-assurance-service@master`, `ts-auth-service@master`, `ts-avatar-service@master`, `ts-basic-service@master`, `ts-cancel-service@master`, `ts-common@master`, `ts-config-service@master`, `ts-consign-price-service@master`, `ts-consign-service@master`, `ts-contacts-service@master`, `ts-delivery-service@master`, `ts-execute-service@master`, `ts-food-delivery-service@master`, `ts-food-service@master`, `ts-gateway-service@master`, `ts-inside-payment-service@master`, `ts-news-service@master`, `ts-notification-service@master`, `ts-order-other-service@master`, `ts-order-service@master`, `ts-payment-service@master`, `ts-preserve-other-service@master`, `ts-preserve-service@master`, `ts-price-service@master`, `ts-rebook-service@master`, `ts-route-plan-service@master`, `ts-route-service@master`, `ts-seat-service@master`, `ts-security-service@master`, `ts-station-food-service@master`, `ts-station-service@master`, `ts-ticket-office-service@master`, `ts-train-food-service@master`, `ts-train-service@master`, `ts-travel-plan-service@master`, `ts-travel-service@master`, `ts-travel2-service@master`, `ts-ui-dashboard@master`, `ts-user-service@master`, `ts-verification-code-service@master`, `ts-voucher-service@master`, `ts-wait-order-service@master`.

```

### Message 1 (user), block 2

```

Inputs from previous nodes:
```

### Message 1 (user), block 3

```

From design_gate:
```

### Message 1 (user), block 4

```
  - Agent: # Hand-off from design_gate

**Verdict:** 9 stories accepted, R1–R10 covered

## Guidance for you

- Build every story, in the order recorded in `delivery.md`; the scope is every story, and a story you leave unfinished is accounted for, never silently dropped.
- Keep the blast radius (`design/blast_radius.md`): repair every dependent you change, as a task ordered with the change.
- Read your story page first, then the requirement pages it cites; plan from the pages, not from this note.
- These surfaces are in scope by the Business Agent's lookups: ts-assurance-service, ts-consign-service, ts-delivery-service, ts-food-service, ts-inside-payment-service, ts-notification-service, ts-order-other-service, ts-order-service, ts-rebook-service, ts-seat-service, ts-ui-dashboard — your story page says which of them your story reaches.
- Blast radius pages already fetched for this run (read them with `shared_read` before designing or planning; `blast_radius_of` returns them from the cache):
- - `blast_radius/ts-rebook-service@master.upstream.md` — ts-rebook-service@master upstream: affected none
- - `blast_radius/ts-seat-service@master.upstream.md` — ts-seat-service@master upstream: affected ts-preserve-other-service@master, ts-preserve-service@master, ts-rebook-service@master, ts-travel-plan-service@master, ts-travel-service@master, ts-travel2-service@master (truncated)
- - `blast_radius/ts-common@master.upstream.md` — ts-common@master upstream: affected ts-travel-service@master, ts-travel2-service@master, ts-admin-basic-info-service@master, ts-order-other-service@master, ts-order-service@master, ts-rebook-service@master, ts-cancel-service@master, ts-admin-travel-service@master, ts-food-service@master, ts-route-plan-service@master, ts-admin-route-service@master, ts-auth-service@master, ts-travel-plan-service@master, ts-preserve-other-service@master, ts-basic-service@master, ts-preserve-service@master, ts-wait-order-service@master, ts-food-delivery-service@master, ts-inside-payment-service@master, ts-seat-service@master, ts-station-food-service@master, ts-security-service@master, ts-admin-user-service@master, ts-user-service@master, ts-assurance-service@master, ts-contacts-service@master, ts-payment-service@master, ts-route-service@master, ts-station-service@master, ts-execute-service@master, ts-train-food-service@master, ts-config-service@master, ts-consign-price-service@master, ts-consign-service@master, ts-price-service@master, ts-admin-order-service@master, ts-notification-service@master, ts-train-service@master, ts-verification-code-service@master, ts-delivery-service@master
- - `blast_radius/ts-inside-payment-service@master.upstream.md` — ts-inside-payment-service@master upstream: affected ts-rebook-service@master, ts-cancel-service@master (truncated)
- - `blast_radius/ts-order-service@master.upstream.md` — ts-order-service@master upstream: affected ts-admin-order-service@master, ts-execute-service@master, ts-cancel-service@master, ts-rebook-service@master, ts-inside-payment-service@master, ts-seat-service@master, ts-preserve-service@master, ts-security-service@master (truncated)
- - `blast_radius/ts-order-other-service@master.upstream.md` — ts-order-other-service@master upstream: affected ts-admin-order-service@master, ts-execute-service@master, ts-rebook-service@master, ts-cancel-service@master, ts-seat-service@master, ts-inside-payment-service@master, ts-preserve-other-service@master, ts-security-service@master (truncated)
- - `blast_radius/ts-food-service@master.upstream.md` — ts-food-service@master upstream: affected ts-preserve-other-service@master, ts-preserve-service@master (truncated)
- - `blast_radius/ts-consign-service@master.upstream.md` — ts-consign-service@master upstream: affected ts-preserve-other-service@master, ts-preserve-service@master (truncated)
- - `blast_radius/ts-rebook-service@master.downstream.md` — ts-rebook-service@master downstream: affected none (truncated)
- - `blast_radius/ts-seat-service@master.downstream.md` — ts-seat-service@master downstream: affected none (truncated)
- - `blast_radius/ts-common@master.downstream.md` — ts-common@master downstream: affected none
- - `blast_radius/ts-inside-payment-service@master.downstream.md` — ts-inside-payment-service@master downstream: affected none (truncated)
- - `blast_radius/ts-order-service@master.downstream.md` — ts-order-service@master downstream: affected none (truncated)
- - `blast_radius/ts-order-other-service@master.downstream.md` — ts-order-other-service@master downstream: affected none (truncated)
- - `blast_radius/ts-food-service@master.downstream.md` — ts-food-service@master downstream: affected none (truncated)
- - `blast_radius/ts-consign-service@master.downstream.md` — ts-consign-service@master downstream: affected none (truncated)
- - `blast_radius/ts-notification-service@master.upstream.md` — ts-notification-service@master upstream: affected ts-cancel-service@master, ts-preserve-other-service@master, ts-preserve-service@master
- - `blast_radius/ts-notification-service@master.downstream.md` — ts-notification-service@master downstream: affected none
- Seeds past the cap, not fetched: ts-ui-dashboard@master — `blast_radius_of` fetches one on request.
- Affected services across them: ts-admin-basic-info-service@master, ts-admin-order-service@master, ts-admin-route-service@master, ts-admin-travel-service@master, ts-admin-user-service@master, ts-assurance-service@master, ts-auth-service@master, ts-basic-service@master, ts-cancel-service@master, ts-config-service@master, ts-consign-price-service@master, ts-consign-service@master, ts-contacts-service@master, ts-delivery-service@master, ts-execute-service@master, ts-food-delivery-service@master, ts-food-service@master, ts-inside-payment-service@master, ts-notification-service@master, ts-order-other-service@master, ts-order-service@master, ts-payment-service@master, ts-preserve-other-service@master, ts-preserve-service@master, ts-price-service@master, ts-rebook-service@master, ts-route-plan-service@master, ts-route-service@master, ts-seat-service@master, ts-security-service@master, ts-station-food-service@master, ts-station-service@master, ts-train-food-service@master, ts-train-service@master, ts-travel-plan-service@master, ts-travel-service@master, ts-travel2-service@master, ts-user-service@master, ts-verification-code-service@master, ts-wait-order-service@master — each appears in a story (`integration_points`, `writes_under`, an impact) or is dismissed by name in `blast_radius.summary` with a reason.
- The spaces of this run in Lorekeeper, as `list_repositories` spells them — pass them, or the ones among them you need, as `space_ids` on every `search_code` call, copied verbatim; search wider only after a scoped search found nothing: `ts-admin-basic-info-service@master`, `ts-admin-order-service@master`, `ts-admin-route-service@master`, `ts-admin-travel-service@master`, `ts-admin-user-service@master`, `ts-assurance-service@master`, `ts-auth-service@master`, `ts-avatar-service@master`, `ts-basic-service@master`, `ts-cancel-service@master`, `ts-common@master`, `ts-config-service@master`, `ts-consign-price-service@master`, `ts-consign-service@master`, `ts-contacts-service@master`, `ts-delivery-service@master`, `ts-execute-service@master`, `ts-food-delivery-service@master`, `ts-food-service@master`, `ts-gateway-service@master`, `ts-inside-payment-service@master`, `ts-news-service@master`, `ts-notification-service@master`, `ts-order-other-service@master`, `ts-order-service@master`, `ts-payment-service@master`, `ts-preserve-other-service@master`, `ts-preserve-service@master`, `ts-price-service@master`, `ts-rebook-service@master`, `ts-route-plan-service@master`, `ts-route-service@master`, `ts-seat-service@master`, `ts-security-service@master`, `ts-station-food-service@master`, `ts-station-service@master`, `ts-ticket-office-service@master`, `ts-train-food-service@master`, `ts-train-service@master`, `ts-travel-plan-service@master`, `ts-travel-service@master`, `ts-travel2-service@master`, `ts-ui-dashboard@master`, `ts-user-service@master`, `ts-verification-code-service@master`, `ts-voucher-service@master`, `ts-wait-order-service@master`.

## Files in the shared workspace

- `design/overview.md` — the Architect's Overview — the prose the fields do not carry
- `design/blast_radius.md` — the design's blast radius: changed, traced, one impact per row with the story that repairs it
- `design/guidance.md` — the Architect's guidance record: what it searched and where the guidance came from
- `delivery.md` — the delivery contract: scope, build order, waves
- `stories.md` — the story index: id, title, priority, requirement ids, dependencies
- `stories/` — one file per story; read `stories/S-1.md` when you need S-1
- `requirements/` — one file per requirement; read `requirements/R1.md` when you need R1


```

### Message 1 (user), block 5

```
## Pre-existing failing tests (preflight)

PREFLIGHT_FAILED_TESTS: 1 — rebook.service.RebookServiceImplTest#testDipatchSeat

- `rebook.service.RebookServiceImplTest#testDipatchSeat` — Cannot invoke "org.springframework.http.ResponseEntity.getBody()" because "reTicket" is null

These tests failed **before this run changed anything**; they are pre-existing, not yours. Repair one only if it directly covers a file you change - its class under test is in your change, or it exercises the behaviour this job asks for - and record every such repair in `implementation.repaired_tests` (`test`, `related_file`, `reason`). Never repair, delete, disable or skip an unrelated one: leave it failing and say so.

The full list with each error is on `shared/baseline_tests.md` - a page of the run's shared workspace: read it with `shared_read` (path `baseline_tests.md`); it is not a file in your workspace, so do not search the filesystem for it.
```
