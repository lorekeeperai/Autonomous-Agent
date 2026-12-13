# Business -> Solutions-Architect: what the architect actually received

The body below is the **verbatim** input Strands assembled for the receiving node and handed to the model. Nothing in this pipeline builds it: `Graph._build_node_input` composes the stakeholder's seed task plus one block per satisfied incoming edge into a `list[ContentBlock]`, passes it straight to the agent, and stores it nowhere - so an agent-level `BeforeInvocationEvent` hook is the only place these bytes exist.

The agent's system prompt is **not** reproduced here: it is the static file `grounding/prompts/architect_design.md`, identical in every run, and inlining it would bury the part that differs.

**One kind of block is not reproduced.** A block carrying a recorded artifact - a `RequirementSet`, a `Design` or a `TaskPlan`, recognised by the same shape predicate the gates parse it with - is replaced by a manifest: a pointer to the file in the run's own directory that holds those bytes, plus a per-field byte and item summary. Measured on a real run, that one block was 99,472 B of a 101,276 B `business_to_sa.md` and 201,113 B of a 202,916 B `sa_to_dev.md`, duplicating `requirements.json` and `design.json` in the run's own directory - a sibling tree rather than this one, since `artifacts_dir` is configured separately - and burying what is only here. **This saves disk and makes this record readable; it saves no model tokens** - this file is written after the model call returned and is never sent to a model.

## Input (4 content block(s))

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

From req_gate:
```

### Message 1 (user), block 4

```
  - Agent: # Hand-off from req_gate

**Verdict:** validated R1–R10 (10 requirements); 10 scope terms, 1 excluded with evidence: by card

## Guidance for you

- Build to the acceptance criteria: every story cites the requirement ids it covers, a whole requirement (`R7`) or one criterion (`R7.2`, the second criterion of R7), and every id in the index is covered by at least one story.
- The requirement page is the requirement: where this note, the index or your reading of the prompt paraphrases one, the page wins.
- Read `requirements.md` first, then every `requirements/<id>.md` you design for, with `shared_read`, before you write a story; nothing is pasted here and nothing downstream re-checks what you skipped.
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
- Seeds past the cap, not fetched: ts-notification-service@master, ts-ui-dashboard@master — `blast_radius_of` fetches one on request.
- Affected services across them: ts-admin-basic-info-service@master, ts-admin-order-service@master, ts-admin-route-service@master, ts-admin-travel-service@master, ts-admin-user-service@master, ts-assurance-service@master, ts-auth-service@master, ts-basic-service@master, ts-cancel-service@master, ts-config-service@master, ts-consign-price-service@master, ts-consign-service@master, ts-contacts-service@master, ts-delivery-service@master, ts-execute-service@master, ts-food-delivery-service@master, ts-food-service@master, ts-inside-payment-service@master, ts-notification-service@master, ts-order-other-service@master, ts-order-service@master, ts-payment-service@master, ts-preserve-other-service@master, ts-preserve-service@master, ts-price-service@master, ts-rebook-service@master, ts-route-plan-service@master, ts-route-service@master, ts-seat-service@master, ts-security-service@master, ts-station-food-service@master, ts-station-service@master, ts-train-food-service@master, ts-train-service@master, ts-travel-plan-service@master, ts-travel-service@master, ts-travel2-service@master, ts-user-service@master, ts-verification-code-service@master, ts-wait-order-service@master — each appears in a story (`integration_points`, `writes_under`, an impact) or is dismissed by name in `blast_radius.summary` with a reason.
- The spaces of this run in Lorekeeper, as `list_repositories` spells them — pass them, or the ones among them you need, as `space_ids` on every `search_code` call, copied verbatim; search wider only after a scoped search found nothing: `ts-admin-basic-info-service@master`, `ts-admin-order-service@master`, `ts-admin-route-service@master`, `ts-admin-travel-service@master`, `ts-admin-user-service@master`, `ts-assurance-service@master`, `ts-auth-service@master`, `ts-avatar-service@master`, `ts-basic-service@master`, `ts-cancel-service@master`, `ts-common@master`, `ts-config-service@master`, `ts-consign-price-service@master`, `ts-consign-service@master`, `ts-contacts-service@master`, `ts-delivery-service@master`, `ts-execute-service@master`, `ts-food-delivery-service@master`, `ts-food-service@master`, `ts-gateway-service@master`, `ts-inside-payment-service@master`, `ts-news-service@master`, `ts-notification-service@master`, `ts-order-other-service@master`, `ts-order-service@master`, `ts-payment-service@master`, `ts-preserve-other-service@master`, `ts-preserve-service@master`, `ts-price-service@master`, `ts-rebook-service@master`, `ts-route-plan-service@master`, `ts-route-service@master`, `ts-seat-service@master`, `ts-security-service@master`, `ts-station-food-service@master`, `ts-station-service@master`, `ts-ticket-office-service@master`, `ts-train-food-service@master`, `ts-train-service@master`, `ts-travel-plan-service@master`, `ts-travel-service@master`, `ts-travel2-service@master`, `ts-ui-dashboard@master`, `ts-user-service@master`, `ts-verification-code-service@master`, `ts-voucher-service@master`, `ts-wait-order-service@master`.
- Each outcome below must be produced by the system named beside it; a system marked `not today` cannot produce it as it is, so a story writes it or the design says why the ask does not need it.
- R1: every booking of the group is updated or none is - ts-order-service and ts-order-other-service (not today)
- R3: seats for all or none, earliest request first - ts-seat-service (not today)
- R4: a seat answer that is late or absent - ts-seat-service (not today)
- R6: a shortfall refuses the charge and names the amount - ts-inside-payment-service (not today); a refund credited on account - ts-inside-payment-service (today)
- R7: a booking keeps its number when it moves between order stores - ts-order-service and ts-order-other-service (not today); insurance still found under the booking number - ts-assurance-service (today)
- R8: the meals the new train offers - ts-train-food-service (today); the stops of the new train - ts-route-service (today)
- R9: a refunded parcel is no longer held for the booking - ts-consign-service (not today)
- R10: one message listing every seat of the group and the amount - ts-notification-service (not today)

## Files in the shared workspace

- `requirements.md` — the index: one row per requirement — id, statement, number of acceptance criteria, existing surfaces, page
- `guidance/business.md` — the Business Agent's guidance record: what it searched, where the guidance came from, whether it fell back to its steering file
- `research/business.md` — what the Business Agent's researchers already found: per question, the components, services, files and dependents named, and the notes
- `requirements/` — one file per requirement; read `requirements/R1.md` when you need R1


```
