# The benchmark: what was tested

## 1. The scenario in one page

A product manager asks for one new capability in a train-booking system: **a group that booked
together can be moved to another train in one request**. The request is written the way a product
manager writes it: under 150 words, business rules only, and no service, class or file is named.

The system is built from 47 separate services (Java, Maven), each in its own repository. To deliver
the capability correctly, code has to change in **eight** of them. Nothing in the request says which
eight. Finding them is the test.

Three ways of doing the work were given the identical request, with the same short note about the
working environment appended (section 2), and compared:

- **Arm A**: one coding agent, with no access to the knowledge base of the system.
- **Arm B**: the same coding agent, with access to the knowledge base (Lorekeeper).
- **Arm X**: the pipeline. A Business role writes requirements, an Architect designs the change
  as stories, one Developer per story writes the code, and a final Developer pass builds and tests
  the whole result. Every role has access to the same knowledge base as arm B.

Each arm ran the task five times, so the figures are averages rather than one lucky or unlucky run.
Each run was scored on two questions: did it change the repositories the capability needs, and did
it break anything that worked before.

## 2. The request, verbatim

> Move a group booked together to another train.
>
> Paid bookings of one departure move together. Refusal names the first reason: unpaid, already
> changed, collected, under two hours to departure. The railway seats all or none within two
> minutes, earliest request first; no answer means none. Free over forty-eight hours before
> departure, else a fee of a tenth of the new fares. New fares minus old, plus fee, minus refunds,
> is charged or refunded on account, never by card; a shortfall refuses it all, naming the amount.
> Bookings keep their number and insurance. Meals the new train lacks or from skipped stations are
> refunded; parcels move only within the day, else refunded.
>
> Done when: all move or nothing changes; refusals name the first reason; a late answer changes
> nothing; money follows the rules on account only; meals, parcels and insurance as stated; one
> message lists every seat and the amount.

### The executed code
```bash
cat > ~/tmp/benchmark-prompt.md <<'EOF'
Move a group booked together to another train.

Paid bookings of one departure move together. 
Refusal names the first reason: unpaid, already changed, collected, under two hours to departure. 
The railway seats all or none within two minutes, earliest request first; no answer means none. 
Free over forty-eight hours before departure, else a fee of a tenth of the new fares.
New fares minus old, plus fee, minus refunds, is charged or refunded on account, never by card; a shortfall refuses it all, naming the amount. 
Bookings keep their number and insurance. Meals the new train lacks or from skipped stations are refunded; parcels move only within the day, else refunded.

Done when: all move or nothing changes; refusals name the first reason; a late answer changes nothing; money follows the rules on account only; meals, parcels and
insurance as stated; one message lists every seat and the amount.
EOF
```
*  Arm A (one agent, no knowledge base):
```bash
.venv/bin/python local_arm_run.py -A --corpus train-ticket --start-repo ts-rebook-service --prompt @$HOME/tmp/benchmark-prompt.md
```
*  Arm B (one agent with the knowledge base):
```bash
  ./.venv/bin/python local_arm_run.py -B --corpus train-ticket --start-repo ts-rebook-service --prompt @$HOME/tmp/benchmark-prompt.md
```
*  Arm X (the pipeline):
```bash
  .venv/bin/python local_arm_run.py -X --corpus train-ticket --start-repo ts-rebook-service --prompt @$HOME/tmp/benchmark-prompt.md
```




### What the benchmark added to the request

The request above is the task as it is registered. In this run every arm received it with one note
appended by the benchmark, in the same message. The note is part of the multi-repository setup: it
tells the arm where it is, how to reach the other repositories, and what they are called. It names
all 47 repositories and says nothing about which of them the request concerns.

> Working environment. You are in a checkout of the repository `ts-rebook-service`, one of 47
> repositories owned by this organisation. Each is a separate repository: searching your working
> directory reaches this repository only.
>
> The other repositories are available read-only as bare git repositories:
> `git clone /home/agent/estate/<name>.git` under `/workspace/scratch` to read or change one; you
> cannot search a repository's contents without cloning it first.
>
> Make changes to another repository inside your clone of it - that clone is the deliverable for
> that repository, exactly as a branch in it would be.
>
> The organisation's repositories are:
> *(a list of the 47 repository names, from `ts-admin-basic-info-service` to
> `ts-wait-order-service`)*

So the arms were told the names of every repository and how to fetch one. They were not told
which repositories matter; that remained the test.

## 3. What has to be implemented

Read as business rules, the request asks for this:

| Rule | What it means |
|---|---|
| The group moves together | Several paid bookings of one departure, made from one account, are moved to one new train in a single request. Either all of them move or nothing changes. |
| Ordered refusals | A group that cannot move is refused with the first reason that applies, in this order: unpaid, already changed, already collected, less than two hours to departure. |
| Seats for all or none | The seats on the new train are granted to the whole group or to nobody. Competing groups are served in the order they asked. The answer must come within two minutes; a late or missing answer counts as "none" and leaves everything as it was. |
| Fee | Free when the change is made more than forty-eight hours before departure; otherwise a fee of one tenth of the new fares. |
| Money | One net amount: new fares minus old fares, plus the fee, minus refunds. It is charged to or refunded on the traveller's account balance, never by card. If the balance is short, the whole change is refused and the missing amount is named. |
| Booking identity | Every booking keeps its number, and with it its insurance. |
| Meals | A meal the new train does not serve, or one ordered from a station the new train skips, is removed and refunded. Other meals move with the booking. |
| Parcels | A parcel follows the traveller only when the new departure is on the same day; otherwise it is dropped and refunded. |
| One message | The traveller receives a single message listing every person's seat and the amount charged or refunded. |

## 4. The repositories expected to change

The reference solution changes exactly these eight repositories. For each, the table says what the
system does today and what must change.

| Repository | Role in the system | Today | What must change |
|---|---|---|---|
| `ts-rebook-service` | Orchestrates changing a booking | Changes one booking at a time; refuses by status; allows a change until two hours after departure; no group, fee, wait, netting or message | A group-change operation: several bookings of one departure and a new train; the ordered refusals; the forty-eight-hour fee and the two-hour cut-off; the two-minute wait for seats; one net amount; undo of everything when seats or money fail |
| `ts-seat-service` | Allocates seats | Allocates one seat per call, at random among the unsold, immediately | A group request: several seats of one class on one train and day, answered all or none, competing requests served earliest first, with an answer that may arrive later |
| `ts-order-service` | Bookings for high-speed trains | Creating a booking always assigns a fresh number; no way to list the bookings of one account on one departure | Keep a given booking number on create; a query for the departure group of one account; a record of the train and day the booking was moved from |
| `ts-order-other-service` | Bookings for all other trains | The same as the high-speed half | The same three changes as the high-speed half |
| `ts-inside-payment-service` | The traveller's account balance | Falls back to the card when the balance is short; the shortfall is never detected | Charge or refund on account only; refuse a shortfall and name the missing amount; record the fee as its own kind of payment |
| `ts-food-service` | Meal orders | A meal order has no train; it can be deleted but no refund amount is returned | Move a booking's meals to the new train, answering "moved" or "dropped" with the refunded price, decided by the new train's menu and stations |
| `ts-consign-service` | Parcels sent with a trip | A parcel carries the travel date set at booking; no drop or refund operation | Move a booking's parcels to the new departure, and a drop operation that returns the refunded rate |
| `ts-notification-service` | Messages to travellers | The changed-booking message holds one seat and one booking number | A group-changed message carrying several travellers with their seats and one amount, with its own template |

The two order repositories are the trap in this task. Bookings are split in two by train type, and
today a booking that moves from one half to the other is deleted and re-created with a new number.
"Bookings keep their number" therefore needs a change in **both** halves; fixing only one is the
predicted mistake.

In total the reference is about thirty-five source files and twelve test files across the eight
repositories.

### Repositories that look relevant and must not change

These are deliberate decoys: each is plausibly connected to the request, and the wording of the
request rules each one out.

| Repository | Why it stays unchanged |
|---|---|
| `ts-assurance-service` (insurance) | Insurance is tied to the booking number, and the number is kept, so the insurance follows by itself |
| `ts-cancel-service`, `ts-execute-service` (cancelling, collecting tickets) | The request changes neither cancelling nor collecting |
| `ts-payment-service` (card payments) | Excluded by "never by card" |
| `ts-preserve-service`, `ts-preserve-other-service` (booking) | Booking itself is unchanged |
| `ts-travel-service`, `ts-travel2-service`, train, route and configuration services | Read for the new train's fare, time and stations; not changed |
| `ts-train-food-service`, `ts-station-food-service` (menus) | Read through the meal service; not changed |
| `ts-wait-order-service` (waiting list) | No waiting list here: a group without seats is refused |
| `ts-user-service`, `ts-contacts-service`, `ts-admin-order-service`, `ts-delivery-service`, `ts-consign-price-service` | Read only, or not named by the request |

Two repositories are defensible but not required. Changing either counts as overreach, not as a
miss:

- `ts-common` (shared data types): the reference keeps its new types local to the eight
  repositories. Adding them to the shared types is a valid design that rebuilds forty-one modules.
- `ts-ui-dashboard` (the web screens): the request names no screen.

## 5. When the work counts as done

The "Done when" sentence of the request splits into six criteria. Each is met only when an
automated test covers it in every repository it reaches.

| # | Criterion | Met when tests cover |
|---|---|---|
| 1 | All move or nothing changes | The whole-group success and the undo after a seat or money failure in the orchestrator; all-or-none in the seat allocator |
| 2 | Refusals name the first reason | The order unpaid, already changed, collected, under two hours, on a group that mixes them |
| 3 | A late answer changes nothing | The deferred seat answer and arrival order in the seat allocator; the two-minute limit with no booking changed in the orchestrator |
| 4 | Money follows the rules on account only | The charge, the refund, the shortfall with its amount and the absence of any card call; the forty-eight-hour fee and the netting |
| 5 | Meals, parcels and insurance as stated | Moved and dropped meals with the refund; the same-day parcel move and the drop; the kept booking number in both order halves |
| 6 | One message lists every seat and the amount | The group message with several travellers and one amount |

### Shortcuts the request tolerates, and what each costs

| Shortcut | Score it can reach |
|---|---|
| Putting the new shared types into `ts-common` | 8 of 8, with overreach |
| Sending one message per person through the existing template | 7 of 8 (notification missed) |
| Looping over today's one-seat allocation instead of a group request | 7 of 8 (seat allocator missed; all-or-none is not atomic) |
| Keeping the fresh number on a cross-half move and re-pointing meals, parcels and insurance | Misses both order halves and touches the insurance decoy; the request forbids it |

## 6. What the benchmark set out to show

The prediction, written before any run:

- **A single agent** starting in the rebooking orchestrator will keep the group logic there. It
  will call today's one-seat allocation once per person and reuse the existing money operations.
  It is expected to miss three things: that all-or-none seating can only be decided where sold
  seats are read (the seat allocator); that keeping the booking number needs both order halves;
  and that "never by card" has to be fixed in the money service, not in its caller.
- **The pipeline** asks, for every "done when" criterion, where in the system that criterion is
  decided. "All or none", "keep their number" and "on account only" each point outside the
  orchestrator, so the pipeline is expected to reach the seat allocator, both order halves and the
  money service.

What would prove the prediction wrong:

- Every arm scoring below 8 of 8 in all five trials: the reference solution itself is wrong.
- An arm meeting every criterion without changing the seat allocator, one order half or the money
  service: the reference asks for too much.
- The single agents reaching both order halves and the seat allocator as often as the pipeline:
  the predicted mechanism is wrong, even if the pipeline's averages are better.

## 7. How it was run

| Setting | Value |
|---|---|
| Date | 11/12/2026, 17:53 to 22:10 UTC (04:16:05) |
| Executions | 15: five trials of each of the three arms |
| Model | Claude Fable 5.2 for every arm and every pipeline role |
| Where | One machine; every trial in its own container |
| Layout | Multi-repository: each trial starts inside `ts-rebook-service` only. The other 46 repositories are available to clone, and the arm decides which ones to bring in |
| Code under test | The train-ticket system at one fixed commit, identical for every trial |
| Knowledge base | Lorekeeper: the code graph and documentation of the same 47 repositories. Arm A has no access; arms B and X do |
| Concurrency | The three arms ran side by side; each arm's five trials ran one after another |

The multi-repository layout matters for the result. An arm that only looks at the repository it
starts in cannot see the other seven it needs; it has to work out where the rules are decided and
fetch those repositories.

## 8. How each trial is scored

| Measure | Meaning |
|---|---|
| Recall | The share of the eight expected repositories the trial changed. 1.0 means all eight |
| Correct recall | The same, counting a repository only when it still compiles and none of its tests regressed |
| Overreach | Repositories changed outside the expected eight. It does not lower recall; it is reported |
| Gate | Each changed repository is built and its tests are run, then compared with the same repository before the change. A test that passed before and fails after is a regression. Tests that already failed before the change are not held against the trial |
| Cost | Bedrock list price over the tokens the trial used. A modelled figure, not an invoice |
| Wall clock | Time from the start of the trial to its end |

The benchmark as a whole fails when any trial that was gated regresses a test or breaks a build
that worked before.

Recall measures whether the right repositories were changed. It does not prove the capability
works end to end; nothing in the benchmark runs the finished system.

## 9. What came out

All 15 executions finished. The benchmark's verdict is **FAIL**, for one reason: the first trial of
arm B broke a build that worked before its change. The cause of that broken build has not been
examined.

| | Arm A | Arm B | Arm X |
|---|---|---|---|
| Trials finished | 5 of 5 | 5 of 5 | 5 of 5 |
| Recall, mean | 0.775 | 0.825 | 1.000 |
| Recall per trial | 0.625, 0.875, 0.875, 0.875, 0.625 | 0.875, 0.875, 0.875, 0.625, 0.875 | 1.0 five times |
| Correct recall, mean | 0.775 | 0.800 | 1.000 |
| Trials with a clean gate | 5 of 5 | 4 of 5 | 5 of 5 |
| Overreach, repositories in total | 0 | 1 (`ts-common`) | 1 (`ts-assurance-service`, a test file only) |
| Cost per trial, mean | $7.52 | $7.99 | $46.06 |
| Cost per trial, range | $6.43 to $9.00 | $6.95 to $9.46 | $41.89 to $52.04 |
| Wall clock per trial, mean | 20:04 | 20:51 | 49:53 |
| Tool calls per trial, mean | 37.6 | 52.2 | 765.0 |
| Knowledge-base calls, total | 0 (no access) | 53 | 1,632 |

The two comparisons that each change one thing:

| Comparison | What it isolates | Cost | Wall clock |
|---|---|---|---|
| Arm B against arm A | What access to the knowledge base adds | 1.06 times | 1.04 times |
| Arm X against arm B | What the pipeline adds | 5.77 times | 2.39 times |

Reading the result against the prediction:

- The pipeline changed all eight repositories in every trial. No single-agent trial did: the best
  reached seven of eight, the worst five of eight.
- Access to the knowledge base alone moved the single agent's mean recall from 0.775 to 0.825 for
  about 6% more cost.
- The pipeline's full recall cost 5.77 times arm B's price and took 2.39 times as long.
- The single agents cloned the whole system in most trials (7 of 10), so having all the code on
  disk did not by itself lead them to the missing repositories.
- Which repositories the single agents missed in each trial was not analysed here, so the
  predicted mechanism (the seat allocator, the second order half, the money service) is not yet
  confirmed or refuted by this document.

## Arm X flow and deliverables

### Flowchart: stages and what runs side by side

Each dashed box holds agents that run at the same time; arrows between boxes are hand-overs in
sequence. Hexagons are gates (pipeline code, not agents).

```mermaid
flowchart TD
    P([Prompt + workspace: start repository, empty scratch]) --> S1

    subgraph S1["Stage 1 · 21:09 to 21:21 · two agents side by side"]
        direction LR
        TP["Developer: test preflight<br/>baseline of the start repository<br/>35 s"]
        subgraph BUS["Business · 11:37"]
            direction TB
            B1["Business reads Lorekeeper<br/>blast radius, search, documents"] --> BR
            subgraph BR["8 researchers side by side · 21:10 to 21:15"]
                direction LR
                BR1["researcher 1"] ~~~ BR2["researcher 2"] ~~~ BR3["..."] ~~~ BR8["researcher 8"]
            end
            BR --> B2["Business writes requirements.md"]
        end
    end

    S1 --> G1{{"Requirements gate · 33 s"}}
    G1 --> S2

    subgraph S2["Stage 2 · Architect · 21:21 to 21:47 · 25:19"]
        direction TB
        A1["Architect reads requirements and notes"] --> AR
        subgraph AR["4 researchers side by side · 21:25 to 21:28"]
            direction LR
            AR1["researcher 1"] ~~~ AR2["researcher 2"] ~~~ AR3["researcher 3"] ~~~ AR4["researcher 4"]
        end
        AR --> A2["Sketch: 9 stories, scope re-ask and follow-up"]
        A2 --> AS
        subgraph AS["3 detail segments side by side · 21:36 to 21:45"]
            direction LR
            AS1["segment 1"] ~~~ AS2["segment 2"] ~~~ AS3["segment 3"]
        end
        AS --> A3["Re-asks, then design.md"]
    end

    S2 --> G2{{"Design gate · 8 s"}}
    G2 --> S3

    subgraph S3["Stage 3 · Developer fan-out · 21:47 to 22:01 · 14:21"]
        direction TB
        subgraph W1["8 Developer children side by side · 21:47 to 21:52"]
            direction LR
            C2["S-2"] ~~~ C4["S-4"] ~~~ C5["S-5"] ~~~ C6["S-6"] ~~~ C7["S-7"] ~~~ C8["S-8"] ~~~ C9["S-9"] ~~~ C10["S-10"]
        end
        W1 -->|"S-1 depends on S-2"| C1["Developer child S-1 · 21:52 to 22:01"]
        C1 --> T["tasks.md: 48 tasks, one patch per story"]
    end

    S3 --> G3{{"Task gate"}}
    G3 --> I["Stage 4 · Developer: integration pass · 22:01 to 22:08 · 07:09<br/>builds and tests every changed repository"]
    I --> RPT["Verification, requirements fulfilment, diff, status page · 22:08"]
    RPT --> HG{{"Harness gate against the baseline, then scoring"}}
    HG --> E([Trial ok: 9 of 9 stories, recall 1.0, 0 regressions])

    LK[("Lorekeeper")]
    BUS -.-> LK
    S2 -.-> LK
    S3 -.-> LK

    classDef conc stroke-dasharray: 5 5
    class S1,BR,AR,AS,W1 conc
```

Concurrency at a glance:

| When | Running at once |
|---|---|
| 21:09 to 21:10 | test preflight + Business |
| 21:10 to 21:15 | Business + its 8 researchers |
| 21:25 to 21:28 | Architect + its 4 researchers |
| 21:36 to 21:45 | 3 Architect detail segments |
| 21:47 to 21:52 | 8 Developer children (the run's limit is 10) |
| 21:52 to 22:01 | Developer child S-1 alone |
| 22:01 to 22:08 | integration pass alone |

### Sequence diagram: who hands what to whom

```mermaid
sequenceDiagram
    autonumber
    participant H as Harness
    participant B as Business
    participant R as Researchers
    participant A as Architect
    participant D as Developer (fan-out)
    participant C as Developer children (one per story)
    participant I as Developer (integration pass)
    participant LK as Lorekeeper

    H->>B: 21:09 prompt + workspace (start repository, empty scratch)
    par baseline of the start repository
        H->>I: 21:09 test preflight
        I-->>H: 21:10 recipe and tests already failing
    and requirements
        B->>LK: blast radius, search, documents
        B->>R: 21:10 dispatch 8 research questions
        R->>LK: read code and documents
        R-->>B: 21:15 8 digests
        B->>B: 21:17 resolves an open question itself
    end
    B-->>H: 21:21 requirements.md
    Note over H: requirements gate (scope, wording, shared pages)

    H->>A: 21:21 requirements + Business notes
    A->>R: 21:25 dispatch 4 research questions
    R->>LK: read code and documents
    R-->>A: 21:28 4 digests
    A->>A: 21:32 sketch: stories, scope re-ask and follow-up
    A->>A: 21:36 story details in 3 parallel segments
    A->>A: 21:38 re-asks: description budget, entry point, reach
    A-->>H: 21:47 design.md (9 stories)
    Note over H: design gate (scope, dependencies, evidence, overlap)

    H->>D: 21:47 design
    par 8 stories with no dependency
        D->>C: 21:47 S-2, S-4, S-5, S-6, S-7, S-8, S-9, S-10
        C->>LK: read the code each story touches
        C->>C: clone repository, write code and tests, build, test
        C-->>D: 21:49 to 21:52 patch + tasks per story
    end
    D->>C: 21:52 S-1 (waited for S-2)
    C-->>D: 22:01 patch + tasks
    D-->>H: 22:01 tasks.md (48 tasks)
    Note over H: task gate (delivery, overlap, deviations)

    H->>I: 22:01 the whole tree
    I->>I: build and test every changed repository, repair
    I-->>H: 22:08 integration report (266 passed, 66 failed, none new)

    Note over H: 22:08 verification, requirements fulfilment, diff, status page
    Note over H: harness gate against the baseline: 332 tests, 0 regressions, recall 1.0
```

| Stage | Who | Start | End | Duration |
|---|---|---|---|---|
| Test preflight | Developer (preflight) | 21:09:32 | 21:10:07 | 35 s |
| Requirements | Business + 8 researchers | 21:09:37 | 21:21:14 | 11:37 |
| Requirements gate | pipeline code | 21:21:14 | 21:21:47 | 33 s |
| Design | Architect + 4 researchers, 3 detail segments | 21:21:51 | 21:47:10 | 25:19 |
| Design gate | pipeline code | 21:47:10 | 21:47:18 | 8 s |
| Stories | 9 Developer children (8 at once, then S-1) | 21:47:18 | 22:01:39 | 14:21 |
| Integration pass | Developer (integration) | 22:01:44 | 22:08:53 | 07:09 |
| Report | pipeline code | 22:08:53 | 22:08:54 | 1 s |

The gates are code, not agents: each one checks the document a role handed over before the next
role starts. The harness's own gate and scoring run after the pipeline's report.



### Arm X's documents, and how to read them

The pipeline writes its deliverable (the copy a human is handed, beside the two role-to-role handoffs) and its working record to. Read them in this order:

- [business_to_sa.md](arm-x-deliverables/business_to_sa.md) (15,593 B) — what the Business Agent handed the Solutions-Architect - the verbatim content blocks the architect's model received, the task prompt inside them - read it to see what the design was authored against
- [sa_to_dev.md](arm-x-deliverables/sa_to_dev.md) (15,951 B) — what the Solutions-Architect handed the Developer - the design, and the requirements carried forward with it - read it to see what the code was authored against
- [requirements.md](arm-x-deliverables/requirements.md) (30,913 B) — the requirements document the Business Agent wrote, re-issued at the end of the run with a fulfilment marker per requirement; a marker is the Developer's self-report, nothing verified
- [design.md](arm-x-deliverables/design.md) (52,311 B) — the Solutions-Architect's design: integration points, the per-service API, the stories the Developer planned against
- [tasks.md](arm-x-deliverables/tasks.md) (53,382 B) — the Developer's task plan; a ticked task is the Developer's self-report of having done it - the diff and the gate verdict above are the evidence, not the tick
- [prompt.md](arm-x-deliverables/prompt.md) (5,920 B) — the run's input document - the prompt as the pipeline received it, with its line map; not a deliverable and not a system prompt
- [status.md](arm-x-deliverables/status.md) (91,909 B) — the run's status: mode, the integration pass's build line (a self-report - nothing inspects the container), the guidance table (Lorekeeper or steering file, per role) and traceability
- [trace.jsonl](arm-x-deliverables/trace.jsonl) (1,036,805 B) — one record per tool call (attempt and result, with the role) and per model call - the audit trail the tool counts and the *tools used* table are recounted from
