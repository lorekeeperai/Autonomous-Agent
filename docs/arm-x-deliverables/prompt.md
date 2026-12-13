# Prompt — `train-ticket-8-group-change-x-5`

**Source:** `cli` · **Reference:** `train-ticket-8-group-change-x-5` · **Mode:** autonomous · **Implementing code:** yes

**This is the run's input, not one of its deliverables.** It is the text the Business Agent
received, recorded before the graph was invoked so that a run which halts at the very first
gate still says what it was asked. No role authored it, no guidance search shaped it, and
nothing in this pipeline has interpreted it here — the requirements the run derived from it
are in `requirements.md`, what the run planned is in `design.md` and `tasks.md`, and what
became of any of it is in `status.md`.

## Where everything in this file is

| lines | what |
|---|---|
| 1–54 | this framing. No role saw any of it. |
| 55 | the **BEGIN PROMPT** marker |
| 57–61 | **the ask** — the request as it was filed (5 lines) |
| 62–117 | **setup appended by the caller that started this run** — the benchmark harness's `Working environment.` note, saying where the other repositories are served and what they are called (56 lines) |
| 118 | the **END PROMPT** marker, and the last line of the file |

The prompt is **lines 57 to 117**: 2,601 characters on 61 lines.
The blank line directly under the BEGIN marker belongs to this file's layout, not to the
prompt. Nothing appears after the END marker, so the prompt's last line is the file's
second-to-last.

## None of this file is a system prompt

Everything between the markers travelled in the **user turn**. A single-agent arm receives it
as the argument to `claude -p` (with no `--system-prompt` or `--append-system-prompt` flag
until 18/09/2026; since then the benchmark's grounded arm B also carries a Lorekeeper-first
rule as `--append-system-prompt`, and the ungrounded arm A none - neither is this text);
the pipeline hands it to the Business Agent as the message to act on. The model
therefore treats all of it as something the user said — it is not privileged, and it can be
argued with or ignored like any other sentence in a request.

The **actual** system prompts are not in this file and never will be. Each role's is built in
`autonomous_agent/roles/factory.py` (`system_prompt=_authoring_prompt(<role>)`, with that
role's steering file and a worked example inlined), and a single-agent arm gets whatever
default system prompt its CLI supplies. This document records the run's **input**, which is a
different thing from the instructions the pipeline wraps around each role.

So the useful distinction inside the block is not user-versus-system. It is **the ask**
versus **ambient setup appended by the caller**: the second reads like a system prompt
because its content is environmental rather than a request, but mechanically it is just
more sentences in the same user message.

## Reading it back

The markers are the boundary, **not** the horizontal rules — the prompt may contain rules of
its own, and the run of 2026-08-20 contained two. Use
`autonomous_agent.ledger.prompt_from_document`, which is the single implementation of this
split, rather than parsing the file by hand.

**▼ BEGIN PROMPT — every line below this one, down to the END marker, is verbatim input ▼**

Move a group booked together to another train.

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

**▲ END PROMPT — every line above this one, back to the BEGIN marker, is verbatim input ▲**
