# Requirements Document

## Introduction

A passenger moves several bookings of one departure to another train in a single request; this document covers what and why and leaves technical design to the design phase. It builds on the existing single-booking rebook in `ts-rebook-service`, which today handles one booking per request, hides the refusal reason behind a generic text, allows changes until two hours after departure, charges no fee, takes payment in a second request that can fall through to the outside (card) payment, and sends no message.

Approach: the rebook service owns the group move and its all-or-nothing outcome (R1, R2, R4, R5). Other systems must produce outcomes they cannot today, and each is a requirement on that system: the seat allocator, taken to be "the railway" (R3); on-account settlement with a shortfall refusal (R6); booking-number retention when the move crosses between the two order stores, where a new number is issued today (R7); meals and parcels (R8, R9); the notification (R10). Insurance, meals and parcels are attached by booking number only, so R7 is what keeps them attached.

Assumptions not carried by one field: orders hold no "booked together" marker, so the group is the bookings the request names, of one account and one departure. Both clocks (two hours, forty-eight hours) run to the booked train's departure; exactly two hours is allowed and exactly forty-eight hours carries the fee. A net amount of zero is neither charged nor refunded. A moved booking is marked as changed, as today. A refused move leaves meals and parcels as they were (R1). The origin and destination of a booking do not change, as today.

Glossary: Group — the bookings named in one request. Booked train — the departure the group holds. Net amount — new fares minus old fares, plus fee, minus refunds. Booking number — the order id.

Out of scope: a group marker at booking time; a new dashboard screen for picking bookings; admin views; partial moves; substitute meals; re-pricing parcels; card payment or card refund; changing cancellation; fee rounding rules (none stated); delivery records of refunded meals (open question in the notes).

Success metric: for every group move request, either every named booking is on the new train with one message sent, or no booking, balance, meal, parcel or insurance differs from before — zero partial outcomes.

Grounding, source-read facts and open questions: `notes/business/group-rebook-grounding.md`; blast radii under `shared/blast_radius/`.

## Requirements

### Requirement R1: As a passenger I want the paid bookings I hold on one departure moved to anothe… — **Fulfilment:** 4 of 4 criteria reported done; cited as a whole by 6 tasks (6 reported done)

**Statement:** As a passenger I want the paid bookings I hold on one departure moved to another train together, changing the existing rebook service, so that my group travels together.

**Input:** The account, the bookings named, the new train, its date and the seat class.

**Logic:** The group is the named bookings; all must belong to the account and to one departure. Either every booking moves to the new train with a new seat, or no booking, balance, meal, parcel or insurance changes.

**Measurable output:** Every booking on the new train with its seat, or every booking unchanged.

**Acceptance criteria:**

- **R1.1** WHEN a group of paid bookings of one departure is moved and every step succeeds THE rebook service SHALL place every booking on the new train.
- **R1.2** IF any booking of the group cannot be moved THEN THE rebook service SHALL leave every booking, balance, meal, parcel and insurance unchanged.
- **R1.3** IF the named bookings belong to more than one departure THEN THE rebook service SHALL refuse the move.
- **R1.4** Assumed: IF a named booking does not exist or belongs to another account THEN THE rebook service SHALL refuse the move.

**Existing surfaces:**

- ts-rebook-service@master::route:POST:/api/v1/rebookservice/rebook
- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.entity.RebookInfo

**Assumption:** Orders carry no group marker (Order fields and repository finders read), so the group is the bookings the request names, of one account and one departure; today's request carries one orderId.

**Producers:** every booking of the group is updated or none is - ts-order-service and ts-order-other-service (not today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| a group booked together | data | in_scope | ts-order-service@master::order.entity.Order, ts-order-other-service@master::other.entity.Order, ts-rebook-service@master::rebook.entity.RebookInfo | none |

### Requirement R2: As a passenger I want a refused move to name the first reason so that I know wh… — **Fulfilment:** 5 of 5 criteria reported done; cited as a whole by 6 tasks (6 reported done)

**Statement:** As a passenger I want a refused move to name the first reason so that I know what to fix, changing the rebook service's existing refusals.

**Input:** The status and booked departure time of each booking in the group; the time the request is received.

**Logic:** Checks run across the whole group in this order: unpaid, already changed, collected, under two hours to the booked train's departure. The refusal names the first check any booking fails and no other.

**Measurable output:** A refusal naming exactly one of the four reasons.

**Acceptance criteria:**

- **R2.1** IF any booking of the group is unpaid THEN THE rebook service SHALL refuse the move naming unpaid.
- **R2.2** IF no booking is unpaid and any booking was already changed THEN THE rebook service SHALL refuse the move naming already changed.
- **R2.3** IF no earlier check fails and any booking is collected THEN THE rebook service SHALL refuse the move naming collected.
- **R2.4** IF no earlier check fails and the booked train departs in under two hours THEN THE rebook service SHALL refuse the move naming the time limit.
- **R2.5** WHEN THE rebook service refuses a move THE rebook service SHALL change nothing.

**Existing surfaces:**

- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.checkTime#2:5ea12c

**Assumption:** Departure is the booked train's, measured when the request is received; exactly two hours is allowed. Today's rule (allowed until two hours after the train starts) and its generic 'not suitable to rebook' text are replaced.

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| departure | clock | in_scope | ts-rebook-service@master::rebook.service.RebookServiceImpl.checkTime#2:5ea12c | none |

### Requirement R3: As a passenger I want the railway to seat my whole group or nobody, earliest re… — **Fulfilment:** 3 of 3 criteria reported done

**Statement:** As a passenger I want the railway to seat my whole group or nobody, earliest request first, changing the existing seat service, so that the group is never split.

**Input:** One seat request for the group: new train, date, from, to, seat class, number of seats.

**Logic:** The seat service answers a group request with one seat per booking or with none. Group requests for the same train and date are served in the order received.

**Measurable output:** One seat per booking of the group, or no seat at all.

**Acceptance criteria:**

- **R3.1** WHEN the new train has a free seat for every booking of the group THE seat service SHALL answer with one distinct seat per booking.
- **R3.2** IF the new train has fewer free seats than the group needs THEN THE seat service SHALL answer with no seat.
- **R3.3** WHEN two group requests compete for the same seats THE seat service SHALL seat the request received first.

**Existing surfaces:**

- ts-seat-service@master::route:POST:/api/v1/seatservice/seats
- ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49
- ts-common@master::edu.fudan.common.entity.Seat

**Assumption:** No component or wiki page names an external railway; the railway is the estate's seat allocator ts-seat-service, which today answers one seat per synchronous call with no ordering.

**Producers:** seats for all or none, earliest request first - ts-seat-service (not today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| the railway | actor | in_scope | ts-seat-service@master::route:POST:/api/v1/seatservice/seats, ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49 | none |

### Requirement R4: As a passenger I want a seat answer that comes late or not at all to change not… — **Fulfilment:** 4 of 4 criteria reported done; cited as a whole by 14 tasks (14 reported done)

**Statement:** As a passenger I want a seat answer that comes late or not at all to change nothing, changing the rebook service's seat step, so that I am never left half moved.

**Input:** The group seat request and the time it was sent.

**Logic:** The rebook service waits two minutes for the seat answer. No answer within two minutes means no seats: the move is refused. An answer arriving later is ignored.

**Measurable output:** A refusal and unchanged bookings when no seat answer arrives in time.

**Acceptance criteria:**

- **R4.1** WHEN the seat answer for all arrives within two minutes THE rebook service SHALL continue the move with those seats.
- **R4.2** IF no seat answer arrives within two minutes THEN THE rebook service SHALL refuse the move.
- **R4.3** WHEN a seat answer arrives after two minutes THE rebook service SHALL change no booking, balance, meal or parcel.
- **R4.4** WHEN a seat answer arrives after two minutes THE seat service SHALL keep no seat held for the group.

**Existing surfaces:**

- ts-rebook-service@master::rebook.service.RebookServiceImpl.dipatchSeat#8:af88f3
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#5:856b63

**Assumption:** The two minutes run from the moment the rebook service sends the group seat request.

**Producers:** a seat answer that is late or absent - ts-seat-service (not today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| two minutes | clock | in_scope | ts-rebook-service@master::rebook.service.RebookServiceImpl.dipatchSeat#8:af88f3 | none |

### Requirement R5: As a passenger I want one net amount for the move, free when early and with a f… — **Fulfilment:** 5 of 5 criteria reported done; cited as a whole by 5 tasks (5 reported done)

**Statement:** As a passenger I want one net amount for the move, free when early and with a fee when late, changing the rebook service's price difference, so that I know what the change costs.

**Input:** Old fare of each booking, new fare of each seat, refunds for meals and parcels, time to the booked departure.

**Logic:** Fee is zero when the booked train departs in over forty-eight hours, else a tenth of the sum of the new fares. Net amount = new fares minus old fares, plus fee, minus refunds; positive is charged, negative is refunded.

**Measurable output:** The fee and the signed net amount for the group.

**Acceptance criteria:**

- **R5.1** WHEN the booked train departs in over forty-eight hours THE rebook service SHALL apply no fee.
- **R5.2** WHEN the booked train departs in forty-eight hours or less THE rebook service SHALL apply a fee of a tenth of the new fares.
- **R5.3** THE rebook service SHALL compute the net amount as new fares minus old fares, plus fee, minus refunds.
- **R5.4** WHEN the net amount is above zero THE rebook service SHALL charge it once for the whole group.
- **R5.5** WHEN the net amount is below zero THE rebook service SHALL refund it once for the whole group.

**Existing surfaces:**

- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifference#2:80361e
- ts-rebook-service@master::route:POST:/api/v1/rebookservice/rebook/difference

**Assumption:** The forty-eight hours run to the booked train's departure; a zero net amount is neither charged nor refunded. Today's two-request flow (rebook, then pay the difference) becomes one settlement inside the move; no fee exists today.

### Requirement R6: As a passenger I want the net amount settled on my account only, changing the e… — **Fulfilment:** 5 of 5 criteria reported done; cited as a whole by 10 tasks (10 reported done)

**Statement:** As a passenger I want the net amount settled on my account only, changing the existing inside payment service, so that my card is never used and a shortfall stops the move.

**Input:** The account and the signed net amount.

**Logic:** A charge is taken from the account balance only; a refund is credited to the account only. When the balance is less than the charge, the charge is refused with the missing amount and the whole move is refused.

**Measurable output:** The account balance after the move, or a refusal naming the shortfall amount.

**Acceptance criteria:**

- **R6.1** WHEN the balance covers the charge THE inside payment service SHALL take the charge from the account.
- **R6.2** WHEN a refund is due THE inside payment service SHALL credit it to the account.
- **R6.3** THE inside payment service SHALL never pass a move's charge to card payment.
- **R6.4** IF the balance is less than the charge THEN THE inside payment service SHALL refuse the charge naming the shortfall amount.
- **R6.5** IF the charge is refused for a shortfall THEN THE rebook service SHALL refuse the whole move naming that amount.

**Existing surfaces:**

- ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl.payDifference#2:219b47
- ts-inside-payment-service@master::route:POST:/api/v1/inside_pay_service/inside_payment/difference
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifferentMoney#5:708b79

**Assumption:** Card is the outside payment in ts-payment-service, which payDifference falls through to today when the balance is short; that path is excluded for a move. The existing drawback credit is reused for refunds.

**Producers:** a shortfall refuses the charge and names the amount - ts-inside-payment-service (not today); a refund credited on account - ts-inside-payment-service (today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| on account | channel | in_scope | ts-inside-payment-service@master::route:POST:/api/v1/inside_pay_service/inside_payment/difference, ts-inside-payment-service@master::route:GET:/api/v1/inside_pay_service/inside_payment/drawback/{userId}/{money} | none |
| by card | channel | excluded | ts-payment-service@master::route:POST:/api/v1/paymentservice/payment, ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl.payDifference#2:219b47 | The ask rules card out; payDifference source shows ts-payment-service is the only outside payment path, reached on shortfall. |

### Requirement R7: As a passenger I want each moved booking to keep its number and its insurance,… — **Fulfilment:** 2 of 3 criteria reported done, 1 not covered; cited as a whole by 14 tasks (14 reported done)

**Statement:** As a passenger I want each moved booking to keep its number and its insurance, changing how the order services store a moved booking, so that everything tied to the number still applies.

**Input:** A booking moved to a train of the same or of the other train family.

**Logic:** A moved booking keeps its booking number whichever order store holds it after the move. Insurance is attached by booking number and is neither removed nor recreated by the move.

**Measurable output:** The same booking number and the same insurance before and after the move.

**Acceptance criteria:**

- **R7.1** WHEN a booking moves to a train held by the same order store THE order service SHALL keep its booking number.
- **R7.2** WHEN a booking moves to a train held by the other order store THE receiving order service SHALL store it under its existing booking number.
- **R7.3** WHEN a booking with insurance is moved THE assurance service SHALL return the same insurance for that booking number.

**Existing surfaces:**

- ts-order-service@master::order.service.OrderServiceImpl.create#2:c18e87
- ts-order-other-service@master::other.service.OrderOtherServiceImpl.create#2:c18e87
- ts-rebook-service@master::rebook.service.RebookServiceImpl.createOrder#3:07f7d1

**Assumption:** Booking number is the order id; today a move between G/D trains and other trains deletes the order and creates one with a new id (create source read), which orphans insurance, meals and parcels. A moved booking is marked changed, as today.

**Producers:** a booking keeps its number when it moves between order stores - ts-order-service and ts-order-other-service (not today); insurance still found under the booking number - ts-assurance-service (today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| insurance | data | in_scope | ts-assurance-service@master::assurance.entity.Assurance, ts-assurance-service@master::route:GET:/api/v1/assuranceservice/assurance/orderid/{orderId} | none |

### Requirement R8: As a passenger I want meals the new train cannot serve refunded and the rest ke… — **Fulfilment:** 4 of 4 criteria reported done; cited as a whole by 11 tasks (11 reported done)

**Statement:** As a passenger I want meals the new train cannot serve refunded and the rest kept, changing how the food service's meal orders follow a moved booking, so that I pay only for meals I can get.

**Input:** The meals attached to each booking; the new train's menu and stops.

**Logic:** A train meal is refunded when the new train does not offer it. A station meal is refunded when its station is not a stop of the new train on the booking's journey. The refund is the meal's recorded price and enters the net amount. Other meals stay attached.

**Measurable output:** The refunded meals with their prices, and the meals still attached to each booking.

**Acceptance criteria:**

- **R8.1** WHEN a booking's train meal is not offered on the new train THE rebook service SHALL refund the meal's price.
- **R8.2** WHEN a booking's station meal is from a station the new train skips THE rebook service SHALL refund the meal's price.
- **R8.3** WHEN a booking's meal is available on the new train THE food service SHALL keep the meal attached to the booking.
- **R8.4** Assumed: WHEN a meal is refunded THE food service SHALL no longer hold it for the booking.

**Existing surfaces:**

- ts-food-service@master::route:GET:/api/v1/foodservice/orders/{orderId}
- ts-food-service@master::route:DELETE:/api/v1/foodservice/orders/{orderId}
- ts-food-service@master::foodsearch.service.FoodServiceImpl.deleteFoodOrder#2:778b14

**Assumption:** Meals are food orders keyed by booking number; no meal refund exists today. Delivery rows that ts-delivery-service built from queue food_delivery are undecided: no removal message exists (see notes/business/group-rebook-grounding.md).

**Producers:** the meals the new train offers - ts-train-food-service (today); the stops of the new train - ts-route-service (today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| meals | data | in_scope | ts-food-service@master::foodsearch.entity.FoodOrder, ts-food-service@master::foodsearch.mq.RabbitSend.send#1:b2ef23, ts-delivery-service@master::delivery.mq.RabbitReceive.process#1:b2ef23 | none |

### Requirement R9: As a passenger I want my parcel to move with me when the new train leaves the s… — **Fulfilment:** 3 of 3 criteria reported done; cited as a whole by 11 tasks (11 reported done)

**Statement:** As a passenger I want my parcel to move with me when the new train leaves the same day and be refunded otherwise, changing how the consign service's parcels follow a moved booking.

**Input:** The parcels attached to each booking; the booked and the new departure days.

**Logic:** A parcel moves with its booking when the new train departs on the same calendar day as the booked train; otherwise it is refunded at its recorded price, which enters the net amount.

**Measurable output:** Each parcel either still attached to its booking or refunded with its price.

**Acceptance criteria:**

- **R9.1** WHEN the new train departs on the same day as the booked train THE consign service SHALL keep the parcel attached to the booking.
- **R9.2** WHEN the new train departs on another day THE rebook service SHALL refund the parcel's price.
- **R9.3** Assumed: WHEN a parcel is refunded THE consign service SHALL no longer hold it for the booking.

**Existing surfaces:**

- ts-consign-service@master::route:GET:/api/v1/consignservice/consigns/order/{id}
- ts-consign-service@master::consign.service.ConsignServiceImpl.updateConsignRecord#2:7b2254
- ts-consign-service@master::route:PUT:/api/v1/consignservice/consigns

**Assumption:** Parcels are consign records keyed by booking number; within the day means the same calendar day as the booked departure. No parcel refund or removal exists today.

**Producers:** a refunded parcel is no longer held for the booking - ts-consign-service (not today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| parcels | data | in_scope | ts-consign-service@master::consign.entity.ConsignRecord, ts-consign-service@master::route:GET:/api/v1/consignservice/consigns/order/{id} | none |

### Requirement R10: As a passenger I want one message listing every new seat and the amount, changi… — **Fulfilment:** 5 of 5 criteria reported done; cited as a whole by 10 tasks (10 reported done)

**Statement:** As a passenger I want one message listing every new seat and the amount, changing the existing order-changed notification and rebook result, so that I have the whole outcome in one place.

**Input:** The moved bookings with their new seats; the signed net amount.

**Logic:** A successful move produces exactly one message for the group, listing each booking number with its new seat and the net amount charged or refunded. The same content is the move's result. A refused move sends no message.

**Measurable output:** One message per successful move containing every seat and the amount.

**Acceptance criteria:**

- **R10.1** WHEN a group move succeeds THE notification service SHALL send one message for the whole group.
- **R10.2** THE message SHALL list the new seat of every booking in the group.
- **R10.3** THE message SHALL state the amount charged or refunded.
- **R10.4** WHEN a group move succeeds THE rebook service SHALL return the same seats and amount as the move's result.
- **R10.5** IF a move is refused THEN THE notification service SHALL send no message.

**Existing surfaces:**

- ts-notification-service@master::notification.service.NotificationServiceImpl.orderChangedSuccess#2:f507d9
- ts-notification-service@master::route:POST:/api/v1/notifyservice/notification/order_changed_success
- ts-ui-dashboard@master::static.assets.js.client_order_list.reBook#3

**Assumption:** The message is the order-changed notification (no caller today, one seat per NotifyInfo) plus the same text as the move's result, which the order-list screen already alerts; no new screen is required.

**Producers:** one message listing every seat of the group and the amount - ts-notification-service (not today)

**Scope terms:**

| Term | Kind | Resolution | Evidence | Reason |
| --- | --- | --- | --- | --- |
| one message | channel | in_scope | ts-notification-service@master::route:POST:/api/v1/notifyservice/notification/order_changed_success, ts-notification-service@master::notification.mq.RabbitReceive.process#1:b2ef23, ts-ui-dashboard@master::static.assets.js.client_order_list.reBook#3 | none |

## Guidance

**Queries:**

- list_repositories
- search_docs: requirements template acceptance criteria EARS definition of ready
- search_spaces: requirements standards documentation conventions
- get_document: PROD@confluence::page.884759 (Guidelines - Product Requirements)
- search_docs: rebook group change train fee refund on account
- search_docs: railway seat allocation operator external system seats
- get_space_overview: ts-rebook-service@master
- blast_radius_of downstream: ts-rebook-service@master
- blast_radius_of upstream: rebook, order, order-other, inside-payment, seat, notification, food, consign, assurance
- dispatch_research: 8 grounding questions (rebook, orders, seat, inside payment, food, consign, assurance, notification + dashboard)

**Sources:**

- PROD@confluence::page.884759 — Guidelines - Product Requirements (active, mandatory)
- PROD@confluence::page.753665 — Guidelines - Product Requirements Authoring (superseded, read for history only)
- ENG@confluence::page.1671519 — Definition of Done
- ARCH@confluence::page.1573683 — SVC - ts-rebook-service
- PROD@confluence::page.1541178 — Persona - Passenger
- ARCH@confluence::page.1541235 — Integration and Data Flow Map

**Fallback:** not used

**Summary:** The Product space's mandatory standard: each requirement is one capability opening with an As a / I want / so that user story, with numbered EARS acceptance criteria (WHEN/IF/WHILE, also WHERE and ubiquitous THE … SHALL) that are testable and cited downstream as N.n; unhappy paths (invalid input, boundary, error outcome) are specified per capability; error criteria name the outcome, not the mechanism; concrete numbers instead of vague words; no implementation detail (endpoints, schemas, frameworks); an Introduction saying the document covers what and why, a glossary, a non-empty Out of Scope list and a measurable success metric. The glossary, out-of-scope list and success metric are carried in the Overview because the rendered document has no section for them; the steering fallback was applied only where the wiki is silent (field budgets, the Assumed: convention, producers). Lorekeeper held signatures and edges but no method bodies, so behavioural facts were confirmed by reading source and are recorded in notes/business/group-rebook-grounding.md.

## Fulfilment

Computed by the pipeline when the run ended, from the task → requirement citations recorded in `trace.jsonl` — the same join as the traceability matrix in `status.md`, so the two cannot disagree. No agent wrote this section.

A task reads `(done)` because the Developer Agent ticked it. That is a self-report that the code was written; it is not independently verified, and nothing in this pipeline checks that the code satisfies the requirement it cites. Read this as bookkeeping, not as acceptance.

A requirement reads `not covered` when no task cites it, directly or through a user story it serves. That is a gap in this specification, not a note about its wording.

A criterion reads `not demonstrated` when its text states a number — a duration, a percentage, a count with a bound — and no task citing it names a test of it, by the criterion's id or by the number, in its title or steps. The tasks may be ticked; nothing recorded here measures the number. A task that cites a requirement and none of its criteria is listed on the requirement's own row as `cited as a whole` and is credited to no criterion.

| Requirement | Tasks | Fulfilment |
| --- | --- | --- |
| R1 — As a passenger I want the paid bookings I hold on one departure moved to anothe… | cited as a whole: S-6/1 (done), S-7/1 (done), S-1/2 (done), S-1/3 (done), S-1/4 (done), S-1/7 (done) | 4 of 4 criteria reported done; cited as a whole by 6 tasks (6 reported done) |
| R2 — As a passenger I want a refused move to name the first reason so that I know wh… | cited as a whole: S-1/2 (done), S-1/3 (done), S-1/4 (done), S-1/5 (done), S-1/7 (done), S-1/9 (done) | 5 of 5 criteria reported done; cited as a whole by 6 tasks (6 reported done) |
| R3 — As a passenger I want the railway to seat my whole group or nobody, earliest re… | — | 3 of 3 criteria reported done |
| R4 — As a passenger I want a seat answer that comes late or not at all to change not… | cited as a whole: S-2/4 (done), S-2/5 (done), S-2/6 (done), S-2/7 (done), S-4/1 (done), S-4/4 (done), S-4/5 (done), S-1/1 (done), S-1/2 (done), S-1/3 (done), S-1/4 (done), S-1/5 (done), S-1/7 (done), S-1/9 (done) | 4 of 4 criteria reported done; cited as a whole by 14 tasks (14 reported done) |
| R5 — As a passenger I want one net amount for the move, free when early and with a f… | cited as a whole: S-1/1 (done), S-1/3 (done), S-1/4 (done), S-1/5 (done), S-1/9 (done) | 5 of 5 criteria reported done; cited as a whole by 5 tasks (5 reported done) |
| R6 — As a passenger I want the net amount settled on my account only, changing the e… | cited as a whole: S-2/3 (done), S-2/5 (done), S-2/6 (done), S-2/7 (done), S-1/1 (done), S-1/2 (done), S-1/3 (done), S-1/4 (done), S-1/5 (done), S-1/9 (done) | 5 of 5 criteria reported done; cited as a whole by 10 tasks (10 reported done) |
| R7 — As a passenger I want each moved booking to keep its number and its insurance,… | cited as a whole: S-2/2 (done), S-2/3 (done), S-2/4 (done), S-2/6 (done), S-2/7 (done), S-6/4 (done), S-7/3 (done), S-1/1 (done), S-1/2 (done), S-1/3 (done), S-1/4 (done), S-1/5 (done), S-1/7 (done), S-1/9 (done) | 2 of 3 criteria reported done, 1 not covered; cited as a whole by 14 tasks (14 reported done) |
| R7.3 — WHEN a booking with insurance is moved THE assurance service SHALL return the same insurance for that booking number. | — | not covered |
| R8 — As a passenger I want meals the new train cannot serve refunded and the rest ke… | cited as a whole: S-2/2 (done), S-2/3 (done), S-2/4 (done), S-2/5 (done), S-2/7 (done), S-1/1 (done), S-1/2 (done), S-1/4 (done), S-1/5 (done), S-1/7 (done), S-1/9 (done) | 4 of 4 criteria reported done; cited as a whole by 11 tasks (11 reported done) |
| R9 — As a passenger I want my parcel to move with me when the new train leaves the s… | cited as a whole: S-2/2 (done), S-2/3 (done), S-2/4 (done), S-2/5 (done), S-2/7 (done), S-1/1 (done), S-1/2 (done), S-1/4 (done), S-1/5 (done), S-1/7 (done), S-1/9 (done) | 3 of 3 criteria reported done; cited as a whole by 11 tasks (11 reported done) |
| R10 — As a passenger I want one message listing every new seat and the amount, changi… | cited as a whole: S-2/2 (done), S-2/3 (done), S-2/4 (done), S-2/5 (done), S-2/6 (done), S-1/1 (done), S-1/2 (done), S-1/3 (done), S-1/5 (done), S-1/7 (done) | 5 of 5 criteria reported done; cited as a whole by 10 tasks (10 reported done) |

Every other criterion is reported done.
