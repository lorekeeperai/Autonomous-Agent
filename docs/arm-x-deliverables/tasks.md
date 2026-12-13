# Implementation Plan

## Overview

# Implementation Plan — merged from 9 per-story plans

**This document was composed by the pipeline, not authored.** Each section below is one story's own plan, written by its own Developer agent against that story alone, with its heading levels shifted down one so this file has a single title. Nothing else in them was changed. No agent saw the whole of this document, and no agent wrote this preamble.

Stories in this plan, in the order they were assigned: `S-2`, `S-4`, `S-5`, `S-6`, `S-7`, `S-8`, `S-9`, `S-10`, `S-1`.

## Story `S-2`

All five clients and their wire DTOs are new files in `rebook.group.client`; exact types are on `notes/S-2.md`. Decisions the story left open: `HeldSeat.seatNo` is a String; `requestSeats` releases the hold itself on deadline, on error, on any refusal other than "Seats not enough", and again when a late answer lands; `recreateParcel` posts the Consign fields without `price` (the consign record has no `isWithin`, so `within` is false unless the caller sets it). Not verified: the peer routes (seats/group, account_charge, group, group/removal, refund, consign DELETE, group_changed_success) are built in parallel, so tests run against a mocked RestTemplate only; no JSON round-trip against the real services was run.

## Story `S-4`

Built in `scratch/ts-seat-service`; peer-facing facts are in `notes/S-4.md`. Decisions the story did not carry: the hold key uses the calendar-day prefix of `travelDate`; seats are the lowest free numbers in passenger order; success texts are `Group seats held` / `Release Success`. `distributeSeat` now answers status 0 `Seats not enough` when every number is sold or held, where it used to loop forever. `SeatServiceImplTest#testDistributeSeat1/2` were already failing (ClassCast from their own mock order) before any edit; both repaired. `testGetLeftTicketOfInterval` and `testGetLeftTicketOfInterva2` fail the same way, cover an untouched method and were left. Not verified: a Spring context start, or the routes against a live order service.

## Story `S-5`

Built as designed in `scratch/ts-inside-payment-service`; state in `notes/S-5.md`. Open question resolved: `SecurityConfig` guards `/api/v1/inside_pay_service/**` by prefix, so it is not edited. The concurrency guard is an in-process per-user lock: it holds for one service instance only, not across replicas. Balance is summed correctly, unlike `queryAccount(String, HttpHeaders)`, which discards its `BigDecimal.add` results. Whole suite: 31 run, 4 fail (`testPay`, `testInitPayment1`, `testInitPayment2`, `testCreateAccount2`); they exercise methods this story did not edit and were left alone. Not verified: that they fail at baseline (the preflight did not cover this repository), nor the route under real security/JPA (tests are mock-based).

## Story `S-6`

Built as designed in `scratch/ts-order-service`; `SecurityConfig` needed no edit (both routes fall under the existing `/order/**` permitAll). Not verified: `insertWithId` native SQL against a real database - the repository is mocked, so rollback is asserted as an exception leaving the `@Transactional(rollbackFor = Exception.class)` method plus the annotation's presence. Whole suite: 71 run, 25 failing, all in the untouched `OrderServiceImplTest` (23) and `OrderControllerTest` (2), on methods this diff does not edit; the preflight never measured this repository, so I could not confirm them as baseline by measurement - the diff is additions only. The 20 new tests pass. Contract as built for S-3: `notes/S-6.md`.

## Story `S-7`

Built as designed, additive only. Open question resolved: `other.config.SecurityConfig` puts `/orderOther/**` under `permitAll` first, so no security edit. Not verified: `insertWithId` against a real database (mocked repository only; column names follow Spring's default snake_case naming) and the transaction rollback itself (only the `@Transactional` annotation and the exception leaving the store are tested). The repository's whole suite has 25 failing tests, all in methods this story did not touch; this repository was not in the preflight, so I could not measure their baseline and left them alone. Peers: an empty removal list answers status 1 with data `[]`. State note: `notes/S-7.md`.

## Story `S-8`

S-8 is built as designed in `scratch/ts-consign-service`: service method first, then the route, each with its tests. Whole suite: 19 run, 2 errors — `ConsignServiceImplTest#testInsertConsignRecord` and `#testUpdateConsignRecord1` (NPE, the price-service `restTemplate.exchange` stub does not match). Neither test nor the methods they exercise were edited; the preflight did not run this repository, so their pre-existing status is inferred from the additive diff, not measured against the baseline tree. Left alone. The 4 new tests and all others pass. Measurable-done "lookup finds none afterwards" is proven only through the mocked `repository.delete` call, not against a database. State note: `notes/S-8.md`.

## Story `S-9`

Additive work in `scratch/ts-notification-service` only; built as the story page states. Open question answered: Freemarker `Configuration` is constructible without Spring; the template tests render `group_changed_success.ftl` from the classpath with the model captured from the mocked `MailService`. Template null-guards scalar fields (`!""`), and an unknown or null `direction` renders the no-amount sentence. R10.4/R10.5 are the caller's (ts-rebook-service) and not built here; the service sends only when called. Not verified: real SMTP delivery and the Spring-context wiring of the new route (MockMvc standalone only).

## Story `S-10`

Removal uses `deleteFoodOrderByOrderId` inside `@Transactional`, as `deleteFoodOrder` does (the story's open question). `orderId` must be a UUID string; a non-UUID throws, as on the existing delete route. The whole ts-food-service suite ends with 8 errors, all in `adminorder.service.FoodServiceImplTest`: the test dereferences `Mockito.any(UUID.class)` (null) before reaching service code. They sit outside this story's paths and were left alone. Not verified: that they fail at baseline — the preflight never built this repository and I could not rewind the tree, so this rests on the stack lines only. Nothing was run against a real database; the "later read finds no meal" condition is covered by mocks only. State for peers: `notes/S-10.md`.

## Story `S-1`

Built as designed; details in `notes/S-1.md`. Decisions the story did not carry: seat class in `GroupMoveResult` and the notification is the class name (`SeatClass.getNameByCode`); the clock is a field with a package-private setter, not a bean; the step-8 undo also runs when the group write itself is refused; a train meal is refunded when the menu cannot be read. With an empty `loginId` (the dashboard sends none) R1.4's account check only proves the bookings share one account, as the design's guard states. Not verified: any live call against S-4..S-10 routes — clients are mocked. `dipatchSeat` stays, unused by rebook; its pre-existing failing test was repaired. Whole suite: 74 run, 0 failed.

## Blast radius

**Changed:**

- ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49
- ts-seat-service@master::seat.service.SeatServiceImpl
- ts-seat-service@master::seat.controller.SeatController
- ts-inside-payment-service@master::inside_payment.controller.InsidePaymentController
- ts-inside-payment-service@master::inside_payment.service.InsidePaymentService
- ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl
- ts-order-service@master::order.controller.OrderController
- ts-order-service@master::order.service.OrderService
- ts-order-service@master::order.service.OrderServiceImpl
- ts-order-service@master::order.repository.OrderRepository
- ts-order-other-service@master::other.controller.OrderOtherController
- ts-order-other-service@master::other.service.OrderOtherService
- ts-order-other-service@master::other.service.OrderOtherServiceImpl
- ts-order-other-service@master::other.repository.OrderOtherRepository
- ts-consign-service@master::consign.controller.ConsignController
- ts-consign-service@master::consign.service.ConsignService
- ts-consign-service@master::consign.service.ConsignServiceImpl
- ts-notification-service@master::notification.controller.NotificationController
- ts-notification-service@master::notification.service.NotificationServiceImpl
- ts-notification-service@master::notification.service.NotificationService
- ts-food-service@master::foodsearch.service.FoodServiceImpl
- ts-food-service@master::foodsearch.controller.FoodController
- ts-food-service@master::foodsearch.service.FoodService
- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifference#2:80361e
- ts-rebook-service@master::rebook.entity.RebookInfo
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#5:856b63
- ts-rebook-service@master::rebook.service.RebookServiceImpl.checkTime#2:5ea12c
- ts-rebook-service@master::rebook.service.RebookServiceImpl.createOrder#3:07f7d1
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#3:07f7d1
- ts-rebook-service@master::rebook.service.RebookServiceImpl.deleteOrder#3:613c61
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifferentMoney#5:708b79
- ts-rebook-service@master::rebook.service.RebookServiceImpl.drawBackMoney#3:613c61
- ts-rebook-service@master::rebook.service.RebookServiceImpl.getOrderByRebookInfo#2:80361e

**Traced:**

- ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49
- ts-seat-service@master::seat.service.SeatServiceImpl
- ts-seat-service@master::seat.controller.SeatController
- ts-inside-payment-service@master::inside_payment.controller.InsidePaymentController
- ts-inside-payment-service@master::inside_payment.service.InsidePaymentService
- ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl
- ts-order-service@master::order.controller.OrderController
- ts-order-service@master::order.service.OrderService
- ts-order-service@master::order.service.OrderServiceImpl
- ts-order-service@master::order.repository.OrderRepository
- ts-order-other-service@master::other.controller.OrderOtherController
- ts-order-other-service@master::other.service.OrderOtherService
- ts-order-other-service@master::other.service.OrderOtherServiceImpl
- ts-order-other-service@master::other.repository.OrderOtherRepository
- ts-consign-service@master::consign.controller.ConsignController
- ts-consign-service@master::consign.service.ConsignService
- ts-consign-service@master::consign.service.ConsignServiceImpl
- ts-notification-service@master::notification.controller.NotificationController
- ts-notification-service@master::notification.service.NotificationServiceImpl
- ts-notification-service@master::notification.service.NotificationService
- ts-food-service@master::foodsearch.service.FoodServiceImpl
- ts-food-service@master::foodsearch.controller.FoodController
- ts-food-service@master::foodsearch.service.FoodService
- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifference#2:80361e
- ts-rebook-service@master::rebook.entity.RebookInfo
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#5:856b63
- ts-rebook-service@master::rebook.service.RebookServiceImpl.checkTime#2:5ea12c
- ts-rebook-service@master::rebook.service.RebookServiceImpl.createOrder#3:07f7d1
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#3:07f7d1
- ts-rebook-service@master::rebook.service.RebookServiceImpl.deleteOrder#3:613c61
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifferentMoney#5:708b79
- ts-rebook-service@master::rebook.service.RebookServiceImpl.drawBackMoney#3:613c61
- ts-rebook-service@master::rebook.service.RebookServiceImpl.getOrderByRebookInfo#2:80361e

**Impacts:**

| Component | Service | Files | Effect | Repaired by (task) |
| --- | --- | --- | --- | --- |
| ts-seat-service@master::seat.service.SeatServiceImplTest.testDistributeSeat1#0 | ts-seat-service | scratch/ts-seat-service/src/test/java/seat/service/SeatServiceImplTest.java | SeatServiceImpl gains a SeatHoldRegistry collaborator the test setup must provide (testDistributeSeat2 likewise). | S-4/5 |
| ts-rebook-service@master::rebook.service.RebookServiceImplTest.testRebook#0 | ts-rebook-service | ts-rebook-service/src/test/java/rebook/service/RebookServiceImplTest.java | Mocked single-order replies and asserted Response no longer match a one-step group move. | S-1/8 |
| ts-rebook-service@master::rebook.service.RebookServiceImplTest.testPayDifference#0 | ts-rebook-service | ts-rebook-service/src/test/java/rebook/service/RebookServiceImplTest.java | Asserted the old pay-difference outcome; payDifference now always answers the status 0 refusal. | S-1/8 |
| ts-rebook-service@master::rebook.controller.RebookControllerTest.testRebook#0 | ts-rebook-service | ts-rebook-service/src/test/java/rebook/controller/RebookControllerTest.java | Fixture and expected body need orderIds and the new result shape. | S-1/9 |
| ts-ui-dashboard@master::static.assets.js.client_order_list.reBook#3 | ts-ui-dashboard | — | Its status 2 branch is never reached; it keeps working with orderId alone and alerts the new msg, so the repair is on the changed side (route kept, orderId fallback). | S-1/7 |

**Summary:** Across this run's 9 per-story plans: 34 existing components changed, 34 traced, 5 impacts carried, each repaired by a task of the merged plan. Composed by the pipeline from each story's own record. `S-2`: additive: no existing component changed `S-4`: SeatServiceImpl gained a hold registry and two methods, distributeSeat skips held seats, and SeatController gained two routes; the upstream trace (depth 2, truncated) reached no component outside ts-seat-service, and the only dependent needing repair is SeatServiceImplTest, done in task 5. POST /seats keeps its shape and success messages for its callers (ts-preserve-service and the others on the cached upstream page: ts-preserve-other-service, ts-rebook-service, ts-travel-service, ts-travel2-service, ts-travel-plan-service), so none is edited; ts-order-service and ts-order-other-service are only read through their existing tickets routes. `S-5`: One method was added to each of the controller, the service interface and its only implementation; no existing method, route or signature changed, and the upstream trace reached no component outside ts-inside-payment-service. ts-rebook-service and ts-cancel-service, named by the space report, call only the unchanged drawback and difference routes, so nothing needs repair. `S-6`: Four ts-order-service types gain methods/routes only (two routes, two service methods, one repository insert, one autowired field); existing routes and signatures are untouched, and the upstream trace reached no component outside ts-order-service. The eight caller services on the upstream page (admin-order, execute, cancel, rebook, inside-payment, seat, preserve, security) call existing routes that did not change, so none needs repair. `S-7`: Four ts-order-other-service types gain members only (two routes, two service methods, one repository insert, one new bean); no existing route, signature or behaviour changes, and the type-level trace found no caller outside the repository. The eight services the upstream page names (admin-order, execute, rebook, cancel, seat, inside-payment, preserve-other, security) call existing routes that are untouched, so none needs a repair; the new routes are called by ts-rebook-service in S-3. `S-8`: One method was added to each of ConsignController, ConsignService and ConsignServiceImpl (the interface's only implementer); no existing method, route, entity or repository changed. The upstream trace reached no other space, and ts-preserve-service and ts-preserve-other-service call only POST /consigns, which is untouched, so nothing needs repair. `S-9`: One method was added to each of NotificationController, NotificationService and NotificationServiceImpl (the interface's only implementer); existing routes, NotifyInfo, RabbitReceive and SecurityConfig are untouched. The upstream trace reached no component outside ts-notification-service, so ts-cancel-service, ts-preserve-service and ts-preserve-other-service (named by the space's upstream page) are unaffected: the routes they call are unchanged. `S-10`: One method was added to each of FoodService, FoodServiceImpl and FoodController with no existing method, route or type altered; the upstream trace of the three reached no component outside ts-food-service, and FoodServiceImpl is the interface's only implementer. ts-preserve-service and ts-preserve-other-service call only POST /api/v1/foodservice/orders, which is untouched, so neither needs a repair. `S-1`: rebook and payDifference were rewritten, RebookInfo gained orderIds and the single-order private helpers were removed; the upstream trace reached no caller outside ts-rebook-service (its own tests only), and ts-ui-dashboard's reBook reaches the route by URL. The three tests are repaired in tasks 8 and 9 and the dashboard keeps working unchanged because the route, orderId fallback and status 1/0 answers are kept.

## Tasks

- [x] S-2/1. Add wire DTOs and the five client interfaces in rebook/group/client — stories S-2 — requirements R4.1, R6.5, R7.2, R8.4, R9.3, R10.1

- [x] S-2/2. Add RestClientSupport: service host, forwarded Authorization, non-throwing call — stories S-2 — requirements R4.2, R6.5
    - depends on: S-2/1

- [x] S-2/3. Add RestSeatGroupClient with 120 s deadline, release and late-answer drop, with tests — stories S-2 — requirements R4.1, R4.2, R4.3
    - depends on: S-2/2

- [x] S-2/4. Add RestAccountClient charge (OK/SHORTFALL/FAILED) and refund, with tests — stories S-2 — requirements R6.5
    - depends on: S-2/2

- [x] S-2/5. Add RestOrderStoreClient upsertGroup/removeGroup for both order stores, with tests — stories S-2 — requirements R7.2
    - depends on: S-2/2

- [x] S-2/6. Add RestAddOnClient for meals, parcels and the train menu, with tests — stories S-2 — requirements R8.4, R9.3
    - depends on: S-2/2

- [x] S-2/7. Add RestNotifyClient findUser and notifyGroup, with tests — stories S-2 — requirements R10.1
    - depends on: S-2/2

- [x] S-4/1. Add seat/entity GroupSeatRequest, GroupPassenger, GroupSeatResult, HeldSeat — stories S-4 — requirements R3.1

- [x] S-4/2. Add SeatHoldRegistry (fair lock per train+date, hold/release/heldSeats with expiry) and SeatHoldRegistryTest — stories S-4 — requirements R3.3, R4.4

- [x] S-4/3. Add SeatService.distributeGroup/releaseGroup and implement all-or-none allocation in SeatServiceImpl — stories S-4 — requirements R3.1, R3.2, R3.3, R4.4
    - depends on: S-4/1, S-4/2

- [x] S-4/4. Make SeatServiceImpl.distributeSeat skip seat numbers under a live hold — stories S-4 — requirements R3.1
    - depends on: S-4/2

- [x] S-4/5. Repair SeatServiceImplTest setup: provide SeatHoldRegistry, fix testDistributeSeat1/2 mocks — stories S-4 — requirements R3.1
    - depends on: S-4/4

- [x] S-4/6. Add SeatServiceImplGroupTest covering test plan items 1-6 — stories S-4 — requirements R3.1, R3.2, R3.3, R4.4
    - depends on: S-4/3, S-4/4

- [x] S-4/7. Add SeatController POST /seats/group and DELETE /seats/group/{requestId} with controller tests — stories S-4 — requirements R3.1, R4.4
    - depends on: S-4/3

- [x] S-5/1. Add accountCharge to InsidePaymentService and InsidePaymentServiceImpl (balance check, type-D Payment, shortfall refusal, per-user lock) — stories S-5 — requirements R6.1, R6.3, R6.4

- [x] S-5/2. Add POST /inside_payment/account_charge to InsidePaymentController — stories S-5 — requirements R6.1
    - depends on: S-5/1

- [x] S-5/3. Test accountCharge in InsidePaymentServiceImplTest: covered, short, no rows, invalid price, no RestTemplate, concurrent charges — stories S-5 — requirements R6.1, R6.3, R6.4
    - depends on: S-5/1

- [x] S-5/4. Test drawBack credits one type-D Money in InsidePaymentServiceImplTest — stories S-5 — requirements R6.2

- [x] S-5/5. Test POST account_charge in InsidePaymentControllerTest — stories S-5 — requirements R6.1
    - depends on: S-5/2

- [x] S-6/1. Add OrderRepository.insertWithId native insert carrying the id — stories S-6 — requirements R7.2

- [x] S-6/2. Add transactional OrderGroupStore.upsertAll/removeAll with OrderGroupStoreTest — stories S-6 — requirements R7.1, R7.2, R1.2, R1.1
    - depends on: S-6/1

- [x] S-6/3. Add OrderService.saveGroup/removeGroup in OrderServiceImpl with OrderGroupServiceTest — stories S-6 — requirements R1.2, R1.1, R7.1
    - depends on: S-6/2

- [x] S-6/4. Add PUT /order/group and POST /order/group/removal to OrderController with OrderGroupControllerTest — stories S-6 — requirements R1.1
    - depends on: S-6/3

- [x] S-7/1. Add native insertWithId to OrderOtherRepository — stories S-7 — requirements R7.2

- [x] S-7/2. Add transactional OrderOtherGroupStore (upsertAll, removeAll) with its unit test — stories S-7 — requirements R7.1, R7.2, R1.1, R1.2
    - depends on: S-7/1

- [x] S-7/3. Add saveGroup and removeGroup to OrderOtherService/Impl with service tests — stories S-7 — requirements R1.1, R1.2
    - depends on: S-7/2

- [x] S-7/4. Add PUT /orderOther/group and POST /orderOther/group/removal to OrderOtherController with controller tests — stories S-7 — requirements R1.1, R7.2
    - depends on: S-7/3

- [x] S-8/1. Add ConsignService.deleteByOrderId(UUID, HttpHeaders) and its ConsignServiceImpl implementation, with service tests (found / none / no RestTemplate) — stories S-8 — requirements R9.3

- [x] S-8/2. Add DELETE /api/v1/consignservice/consigns/order/{id} to ConsignController, with MockMvc tests — stories S-8 — requirements R9.3
    - depends on: S-8/1

- [x] S-9/1. Add GroupNotifyInfo and GroupSeat DTOs in notification/entity — stories S-9 — requirements R10.2, R10.3

- [x] S-9/2. Add group_changed_success.ftl listing each seat and the amount sentence by direction — stories S-9 — requirements R10.2, R10.3
    - depends on: S-9/1

- [x] S-9/3. Add NotificationService.groupChangedSuccess and its impl: one mail, false on empty seats/blank email/send failure — stories S-9 — requirements R10.1
    - depends on: S-9/1, S-9/2

- [x] S-9/4. Add POST /notification/group_changed_success to NotificationController — stories S-9 — requirements R10.1
    - depends on: S-9/3

- [x] S-9/5. NotificationServiceImplTest: one mail for three seats, rendered seats and amount per direction, no-send and failure paths — stories S-9 — requirements R10.1, R10.2, R10.3
    - depends on: S-9/3

- [x] S-9/6. NotificationControllerTest: MockMvc POST group_changed_success answers 200 true with seats bound — stories S-9 — requirements R10.1
    - depends on: S-9/4

- [x] S-10/1. Add FoodService.refundFoodOrder and FoodServiceImpl.refundFoodOrder: remove the booking's meal, return it as data — stories S-10 — requirements R8.4

- [x] S-10/2. Add FoodController DELETE /api/v1/foodservice/orders/{orderId}/refund -> refundFoodOrder, HTTP 200 — stories S-10 — requirements R8.4
    - depends on: S-10/1

- [x] S-10/3. Add foodsearch/service/FoodServiceImplRefundTest: found, none, publishes nothing, deleteFoodOrder contract kept — stories S-10 — requirements R8.4, R8.3
    - depends on: S-10/1

- [x] S-10/4. Add foodsearch/controller/FoodControllerRefundTest: MockMvc refund DELETE answers 200 with the Response; plain delete route untouched — stories S-10 — requirements R8.4, R8.3
    - depends on: S-10/2

- [x] S-1/1. Add RefusalReason, Refusal and GroupChecks.firstRefusal under rebook/group/rules with GroupChecksTest — stories S-1 — requirements R2.1, R2.2, R2.3, R2.4, R1.3, R1.4

- [x] S-1/2. Add MoveMath.fee/net with MoveMathTest — stories S-1 — requirements R5.1, R5.2, R5.3

- [x] S-1/3. Add AddOnRules keepTrainMeal/keepStationMeal/keepParcel with AddOnRulesTest — stories S-1 — requirements R8.1, R8.2, R9.1, R9.2
    - depends on: S-1/1

- [x] S-1/4. Add GroupMoveResult with summary() and GroupMoveResultTest — stories S-1 — requirements R10.4

- [x] S-1/5. Add orderIds (default empty) to RebookInfo and log it in RebookController — stories S-1 — requirements R1.1

- [x] S-1/6. Rewrite RebookServiceImpl.rebook as the ten-step group move with undo stack over S-2 clients — stories S-1 — requirements R1.1, R1.2, R2.5, R4.1, R4.2, R4.3, R5.4, R5.5, R6.5, R7.1, R7.2, R8.1, R8.2, R9.2, R10.4, R10.5
    - depends on: S-1/1, S-1/2, S-1/3, S-1/4, S-1/5

- [x] S-1/7. Make payDifference answer the fixed status 0 refusal and drop the dead single-order helpers — stories S-1 — requirements R5.4, R6.5
    - depends on: S-1/6

- [x] S-1/8. Repair RebookServiceImplTest: testRebook, testPayDifference, testDipatchSeat; add refusal, timeout, shortfall and undo cases — stories S-1 — requirements R1.1, R1.2, R1.3, R1.4, R2.1, R2.5, R4.2, R4.3, R5.4, R5.5, R6.5, R7.2, R8.1, R9.2, R10.4, R10.5
    - depends on: S-1/6, S-1/7

- [x] S-1/9. Repair RebookControllerTest.testRebook for orderIds and the GroupMoveResult body; add orderId-alone case — stories S-1 — requirements R10.4, R1.1
    - depends on: S-1/4, S-1/5

## Deviations

| Design said | Built | Why |
| --- | --- | --- |
| S-2 description (SeatGroupClient.requestSeats: release on deadline) | release(requestId) is also sent on a transport error, on a status 1 answer without seats, on any status 0 text other than "Seats not enough" (all mapped to TIMEOUT), and once more when a late answer arrives. | R4.3/R4.4: in each of those cases the seat service may hold seats the move will not use; the DELETE answers status 1 whether or not a hold exists. |
| S-2 description, open question on ParcelDto / recreateParcel | ParcelDto mirrors ConsignRecord plus a `within` flag; recreateParcel posts the Consign request fields (id, orderId, accountId, handleDate, targetDate, from, to, consignee, phone, weight, within) and no price. | ConsignRecord in ts-consign-service source carries price but no isWithin, and POST consigns takes Consign, which has isWithin and no price; the consign service re-prices on insert. |
| S-2 shared_conventions SeatGroupClient (HeldSeat{orderId, seatNo}, type unstated) | HeldSeat.seatNo is a String; the outcome enums are nested as SeatAnswer.Outcome and ChargeAnswer.Outcome. | The convention names no type; Order.seatNumber is a String and Jackson reads a JSON number into it. Recorded on notes/S-2.md for S-1. |
| S-4 description, 'Edit SeatServiceImpl.distributeSeat' (shape and messages unchanged) | distributeSeat answers status 0 'Seats not enough' with null data when every seat number 1..totalNum is sold or held; the two success answers are unchanged. | The old random retry loop never ends when no number is free, and live holds make that case reachable. |
| S-4 description, SeatHoldRegistry method list | Added seatsOf(requestId), now() and setClock(Clock); hold takes an ordered List<Integer>; the pair key uses the first 10 characters of travelDate. | Answering a repeated requestId needs the held seats in passenger order, the late check needs the registry clock, and callers format travelDate differently. |
| S-4 blast-radius impact row (SeatServiceImplTest setup only) | testDistributeSeat1/2 also had their mocks changed to return the sold-ticket answer and totalNum set to 5. | Both tests failed before this story with a ClassCastException from their own mock order, so providing the registry alone would not make them pass. |
| S-1 description ("Also named by the design": dipatchSeat, updateOrder, createOrder, deleteOrder, payDifferentMoney, drawBackMoney) | The private single-order helpers and checkTime were deleted as dead code; public dipatchSeat was kept untouched though rebook no longer calls it. | The group move goes through S-2's clients only; dipatchSeat is public and has its own test, so it was left rather than removed. |
| S-1 description (rules take java.time.Clock; no Clock wiring stated) | RebookServiceImpl holds a Clock field defaulting to Clock.systemDefaultZone() with a package-private setClock used by tests. | The service has no Clock bean and a config class lies outside the story's writes_under. |
| notes/group-move-sequence.md step 8 (undo of completed steps only) | The step-8 undo is registered before the group write, so it also runs when that write is refused. | A transport error can hide a committed write; the undo calls are idempotent by the order-store contract. |

## Verification

**Integration pass:** failed (compiled) · **Tests run:** 332 · **Failed:** 66

| Repository | Build | Tests run | Failed | Failing tests |
| --- | --- | --- | --- | --- |
| ts-rebook-service | ok | 74 | 0 | — |
| scratch/ts-seat-service | failed | 25 | 2 | `SeatServiceImplTest.testGetLeftTicketOfInterva2:170 » ClassCast (fails at HEAD too)`, `SeatServiceImplTest.testGetLeftTicketOfInterval:135 » ClassCast (fails at HEAD too)` |
| scratch/ts-inside-payment-service | failed | 31 | 4 | `InsidePaymentServiceImplTest.testCreateAccount2:102 (fails at HEAD too)`, `InsidePaymentServiceImplTest.testInitPayment1:198 (fails at HEAD too)`, `InsidePaymentServiceImplTest.testInitPayment2:204 » NoSuchElement (fails at HEAD too)`, `InsidePaymentServiceImplTest.testPay:81 » NullPointer (fails at HEAD too)` |
| scratch/ts-order-service | failed | 71 | 25 | `OrderControllerTest.testQueryOrders, testQueryOrdersForRefresh (fail at HEAD too)`, `OrderServiceImplTest: 23 tests (the same 23 fail at HEAD)` |
| scratch/ts-order-other-service | failed | 65 | 25 | `OrderOtherControllerTest.testQueryOrders, testQueryOrdersForRefresh (fail at HEAD too)`, `OrderOtherServiceImplTest: 23 tests (the same 23 fail at HEAD)` |
| scratch/ts-consign-service | failed | 19 | 2 | `ConsignServiceImplTest.testInsertConsignRecord:57 » NullPointer (fails at HEAD too)`, `ConsignServiceImplTest.testUpdateConsignRecord1:76 » NullPointer (fails at HEAD too)` |
| scratch/ts-notification-service | ok | 22 | 0 | — |
| scratch/ts-food-service | failed | 25 | 8 | `adminorder.service.FoodServiceImplTest: 8 tests (the same 8 fail at HEAD)` |

**Still failing:** `All 66 failures below also fail at HEAD of their repository (measured on a /tmp export of HEAD); none is on the preflight list, which covered ts-rebook-service only. None was repaired.`, `scratch/ts-seat-service (2): SeatServiceImplTest.testGetLeftTicketOfInterva2:170 » ClassCast class edu.fuda...; SeatServiceImplTest.testGetLeftTicketOfInterval:135 » ClassCast class edu.fuda...`, `scratch/ts-inside-payment-service (4): InsidePaymentServiceImplTest.testCreateAccount2:102 expected:<Response(status=0, msg=Create Account Failed, Account already Exists, data=null)> but was:<Response(status=1, msg=Create Account Success, data=null)>; InsidePaymentServiceImplTest.testInitPayment1:198; InsidePaymentServiceImplTest.testInitPayment2:204 » NoSuchElement No value pre...; InsidePaymentServiceImplTest.testPay:81 » NullPointer Cannot invoke "org.sprin...`, `scratch/ts-order-service (25): OrderControllerTest.testQueryOrders:91 and testQueryOrdersForRefresh:102 expected:<Response(status=null, msg=null, data=null)> but was:<null>; OrderServiceImplTest.testAddNewOrder1:346 expected:<Response(status=0, msg=Order already exist, data=null)> but was:<Response(status=1, msg=Add new Order Success, ...)>; OrderServiceImplTest errors (NoSuchElement No value present / NullPointer Cannot invoke ...): testAlterOrder2:133, testCancelOrder1:215, testCancelOrder2:222, testCreate1:89, testCreate2:99, testDeleteOrder1:325, testDeleteOrder2:333, testFindOrderById1:70, testFindOrderById2:78, testGetOrderById1:302, testGetOrderById2:309, testGetOrderPrice1:271, testGetOrderPrice2:278, testInitOrder2:115, testModifyOrder1:255, testModifyOrder2:262, testPayOrder1:286, testPayOrder2:293, testQueryForStationId:191, testQueryOrders:154, testSaveChanges2:206, testUpdateOrder2:370`, `scratch/ts-order-other-service (25): OrderOtherControllerTest.testQueryOrders:94 and testQueryOrdersForRefresh:105 expected:<Response(status=null, msg=null, data=null)> but was:<null>; OrderOtherServiceImplTest.testAddNewOrder1:349 expected:<Response(status=0, msg=Order already exist, data=null)> but was:<Response(status=1, msg=Success, ...)>; OrderOtherServiceImplTest errors (NoSuchElement No value present / NullPointer Cannot invoke ...): testAlterOrder2:137, testCancelOrder1:219, testCancelOrder2:226, testCreate1:93, testCreate2:103, testDeleteOrder1:328, testDeleteOrder2:336, testFindOrderById1:74, testFindOrderById2:82, testGetOrderById1:305, testGetOrderById2:312, testGetOrderPrice1:274, testGetOrderPrice2:281, testInitOrder2:119, testModifyOrder1:258, testModifyOrder2:265, testPayOrder1:289, testPayOrder2:296, testQueryForStationId:195, testQueryOrders:158, testSaveChanges2:210, testUpdateOrder2:373`, `scratch/ts-consign-service (2): ConsignServiceImplTest.testInsertConsignRecord:57 » NullPointer Cannot invoke ...; ConsignServiceImplTest.testUpdateConsignRecord1:76 » NullPointer Cannot invoke...`, `scratch/ts-food-service (8, adminorder.service.FoodServiceImplTest): testCreateFoodOrder1:42 NullPointer Cannot invoke "java.ut...; testDeleteFoodOrder1:59 NullPointer; testFindByOrderId1:111 NullPointer; testUpdateFoodOrder1:93 NullPointer; testCreateFoodOrder2, testDeleteFoodOrder2, testUpdateFoodOrder2, testFindByOrderId2: setUp:36 InvalidUseOfMatchers`, `SeatServiceImplTest.testGetLeftTicketOfInterva2:170 » ClassCast (fails at HEAD too)`, `SeatServiceImplTest.testGetLeftTicketOfInterval:135 » ClassCast (fails at HEAD too)`, `InsidePaymentServiceImplTest.testCreateAccount2:102 (fails at HEAD too)`, `InsidePaymentServiceImplTest.testInitPayment1:198 (fails at HEAD too)`, `InsidePaymentServiceImplTest.testInitPayment2:204 » NoSuchElement (fails at HEAD too)`, `InsidePaymentServiceImplTest.testPay:81 » NullPointer (fails at HEAD too)`, `OrderControllerTest.testQueryOrders, testQueryOrdersForRefresh (fail at HEAD too)`, `OrderServiceImplTest: 23 tests (the same 23 fail at HEAD)`, `OrderOtherControllerTest.testQueryOrders, testQueryOrdersForRefresh (fail at HEAD too)`, `OrderOtherServiceImplTest: 23 tests (the same 23 fail at HEAD)`, `ConsignServiceImplTest.testInsertConsignRecord:57 » NullPointer (fails at HEAD too)`, `ConsignServiceImplTest.testUpdateConsignRecord1:76 » NullPointer (fails at HEAD too)`, `adminorder.service.FoodServiceImplTest: 8 tests (the same 8 fail at HEAD)`

**Repaired pre-existing tests:**

- `SeatServiceImplTest#testDistributeSeat1` (`scratch/ts-seat-service/src/main/java/seat/service/SeatServiceImpl.java`) — Covers distributeSeat, edited here; failed before the edit on its own mock order.
- `SeatServiceImplTest#testDistributeSeat2` (`scratch/ts-seat-service/src/main/java/seat/service/SeatServiceImpl.java`) — Covers distributeSeat, edited here; failed before the edit on its own mock order.
- `rebook.service.RebookServiceImplTest#testDipatchSeat` (`ts-rebook-service/src/main/java/rebook/service/RebookServiceImpl.java`) — Covers RebookServiceImpl, which this story rewrites; the stub's URL never matched the call.

### Stories' own runs (self-reported, may overlap)

| Story | Built | Tests run | Failed | Repaired | Modules |
| --- | --- | --- | --- | --- | --- |
| S-2 | ✓ | 43 | 1 | 0 | `ts-rebook-service` |
| S-4 | ✓ | 25 | 2 | 2 | `ts-seat-service` |
| S-5 | ✓ | 31 | 4 | 0 | `ts-inside-payment-service` |
| S-6 | ✓ | 71 | 25 | 0 | `ts-order-service` |
| S-7 | ✓ | 65 | 25 | 0 | `ts-order-other-service` |
| S-8 | ✓ | 19 | 2 | 0 | `ts-consign-service` |
| S-9 | ✓ | 22 | 0 | 0 | `ts-notification-service` |
| S-10 | ✓ | 25 | 8 | 0 | `ts-food-service` |
| S-1 | ✓ | 74 | 0 | 1 | `ts-rebook-service` |

## Implementation

**Requirements:** R4.1, R4.2, R4.3, R6.5, R7.2, R8.4, R9.3, R10.1, R3.1, R3.2, R3.3, R4.4, R6.1, R6.2, R6.3, R6.4, R1.1, R1.2, R7.1, R10.2, R10.3, R8.3, R1.3, R1.4, R2.1, R2.2, R2.3, R2.4, R2.5, R5.1, R5.2, R5.3, R5.4, R5.5, R8.1, R8.2, R9.1, R9.2, R10.4, R10.5

**Files added:**

- ts-rebook-service/src/main/java/rebook/group/client/AccountClient.java
- ts-rebook-service/src/main/java/rebook/group/client/AddOnClient.java
- ts-rebook-service/src/main/java/rebook/group/client/ChargeAnswer.java
- ts-rebook-service/src/main/java/rebook/group/client/GroupNotifyInfo.java
- ts-rebook-service/src/main/java/rebook/group/client/GroupNotifySeat.java
- ts-rebook-service/src/main/java/rebook/group/client/GroupSeatPassenger.java
- ts-rebook-service/src/main/java/rebook/group/client/GroupSeatRequest.java
- ts-rebook-service/src/main/java/rebook/group/client/HeldSeat.java
- ts-rebook-service/src/main/java/rebook/group/client/MealDto.java
- ts-rebook-service/src/main/java/rebook/group/client/NotifyClient.java
- ts-rebook-service/src/main/java/rebook/group/client/OrderStoreClient.java
- ts-rebook-service/src/main/java/rebook/group/client/ParcelDto.java
- ts-rebook-service/src/main/java/rebook/group/client/RestAccountClient.java
- ts-rebook-service/src/main/java/rebook/group/client/RestAddOnClient.java
- ts-rebook-service/src/main/java/rebook/group/client/RestClientSupport.java
- ts-rebook-service/src/main/java/rebook/group/client/RestNotifyClient.java
- ts-rebook-service/src/main/java/rebook/group/client/RestOrderStoreClient.java
- ts-rebook-service/src/main/java/rebook/group/client/RestSeatGroupClient.java
- ts-rebook-service/src/main/java/rebook/group/client/SeatAnswer.java
- ts-rebook-service/src/main/java/rebook/group/client/SeatGroupClient.java
- ts-rebook-service/src/main/java/rebook/group/client/UserDto.java
- ts-rebook-service/src/test/java/rebook/group/client/RestStub.java
- ts-rebook-service/src/test/java/rebook/group/client/RestSeatGroupClientTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/client/RestAccountClientTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/client/RestOrderStoreClientTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/client/RestAddOnClientTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/client/RestNotifyClientTest.java (test)
- scratch/ts-seat-service/src/main/java/seat/entity/GroupSeatRequest.java
- scratch/ts-seat-service/src/main/java/seat/entity/GroupPassenger.java
- scratch/ts-seat-service/src/main/java/seat/entity/GroupSeatResult.java
- scratch/ts-seat-service/src/main/java/seat/entity/HeldSeat.java
- scratch/ts-seat-service/src/main/java/seat/service/SeatHoldRegistry.java
- scratch/ts-seat-service/src/test/java/seat/service/SeatHoldRegistryTest.java (test)
- scratch/ts-seat-service/src/test/java/seat/service/SeatServiceImplGroupTest.java (test)
- scratch/ts-order-service/src/main/java/order/service/OrderGroupStore.java
- scratch/ts-order-service/src/test/java/order/service/OrderGroupStoreTest.java (test)
- scratch/ts-order-service/src/test/java/order/service/OrderGroupServiceTest.java (test)
- scratch/ts-order-service/src/test/java/order/controller/OrderGroupControllerTest.java (test)
- scratch/ts-order-other-service/src/main/java/other/service/OrderOtherGroupStore.java
- scratch/ts-order-other-service/src/test/java/other/service/OrderOtherGroupStoreTest.java (test)
- scratch/ts-notification-service/src/main/java/notification/entity/GroupNotifyInfo.java
- scratch/ts-notification-service/src/main/java/notification/entity/GroupSeat.java
- scratch/ts-notification-service/src/main/resources/templates/group_changed_success.ftl
- scratch/ts-food-service/src/test/java/foodsearch/service/FoodServiceImplRefundTest.java (test)
- scratch/ts-food-service/src/test/java/foodsearch/controller/FoodControllerRefundTest.java (test)
- ts-rebook-service/src/main/java/rebook/group/rules/RefusalReason.java
- ts-rebook-service/src/main/java/rebook/group/rules/Refusal.java
- ts-rebook-service/src/main/java/rebook/group/rules/GroupChecks.java
- ts-rebook-service/src/main/java/rebook/group/rules/MoveMath.java
- ts-rebook-service/src/main/java/rebook/group/rules/AddOnRules.java
- ts-rebook-service/src/main/java/rebook/group/rules/GroupMoveResult.java
- ts-rebook-service/src/test/java/rebook/group/rules/GroupChecksTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/rules/MoveMathTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/rules/AddOnRulesTest.java (test)
- ts-rebook-service/src/test/java/rebook/group/rules/GroupMoveResultTest.java (test)

**Files modified:**

- scratch/ts-seat-service/src/main/java/seat/controller/SeatController.java
- scratch/ts-seat-service/src/main/java/seat/service/SeatService.java
- scratch/ts-seat-service/src/main/java/seat/service/SeatServiceImpl.java
- scratch/ts-seat-service/src/test/java/seat/controller/SeatControllerTest.java (test)
- scratch/ts-seat-service/src/test/java/seat/service/SeatServiceImplTest.java (test)
- scratch/ts-inside-payment-service/src/main/java/inside_payment/service/InsidePaymentService.java
- scratch/ts-inside-payment-service/src/main/java/inside_payment/service/InsidePaymentServiceImpl.java
- scratch/ts-inside-payment-service/src/main/java/inside_payment/controller/InsidePaymentController.java
- scratch/ts-inside-payment-service/src/test/java/inside_payment/service/InsidePaymentServiceImplTest.java (test)
- scratch/ts-inside-payment-service/src/test/java/inside_payment/controller/InsidePaymentControllerTest.java (test)
- scratch/ts-order-service/src/main/java/order/controller/OrderController.java
- scratch/ts-order-service/src/main/java/order/repository/OrderRepository.java
- scratch/ts-order-service/src/main/java/order/service/OrderService.java
- scratch/ts-order-service/src/main/java/order/service/OrderServiceImpl.java
- scratch/ts-order-other-service/src/main/java/other/controller/OrderOtherController.java
- scratch/ts-order-other-service/src/main/java/other/repository/OrderOtherRepository.java
- scratch/ts-order-other-service/src/main/java/other/service/OrderOtherService.java
- scratch/ts-order-other-service/src/main/java/other/service/OrderOtherServiceImpl.java
- scratch/ts-order-other-service/src/test/java/other/controller/OrderOtherControllerTest.java (test)
- scratch/ts-order-other-service/src/test/java/other/service/OrderOtherServiceImplTest.java (test)
- scratch/ts-consign-service/src/main/java/consign/controller/ConsignController.java
- scratch/ts-consign-service/src/main/java/consign/service/ConsignService.java
- scratch/ts-consign-service/src/main/java/consign/service/ConsignServiceImpl.java
- scratch/ts-consign-service/src/test/java/consign/controller/ConsignControllerTest.java (test)
- scratch/ts-consign-service/src/test/java/consign/service/ConsignServiceImplTest.java (test)
- scratch/ts-notification-service/src/main/java/notification/controller/NotificationController.java
- scratch/ts-notification-service/src/main/java/notification/service/NotificationService.java
- scratch/ts-notification-service/src/main/java/notification/service/NotificationServiceImpl.java
- scratch/ts-notification-service/src/test/java/notification/controller/NotificationControllerTest.java (test)
- scratch/ts-notification-service/src/test/java/notification/service/NotificationServiceImplTest.java (test)
- scratch/ts-food-service/src/main/java/foodsearch/service/FoodService.java
- scratch/ts-food-service/src/main/java/foodsearch/service/FoodServiceImpl.java
- scratch/ts-food-service/src/main/java/foodsearch/controller/FoodController.java
- ts-rebook-service/src/main/java/rebook/service/RebookServiceImpl.java
- ts-rebook-service/src/main/java/rebook/entity/RebookInfo.java
- ts-rebook-service/src/main/java/rebook/controller/RebookController.java
- ts-rebook-service/src/test/java/rebook/service/RebookServiceImplTest.java (test)
- ts-rebook-service/src/test/java/rebook/controller/RebookControllerTest.java (test)

**Test command:** `(cd ts-rebook-service && mvn -B -o -q test -Dtest='Rest*ClientTest' -DfailIfNoTests=false) && (cd scratch/ts-seat-service && mvn -B -o -fae test) && (cd scratch/ts-inside-payment-service && mvn -B -o -fae test) && (cd scratch/ts-order-service && mvn -B -o -fae test -Dtest='OrderGroup*Test' -DfailIfNoTests=false) && (cd scratch/ts-order-other-service && mvn -B -o -fae test) && (cd scratch/ts-consign-service && mvn -B -o -fae test) && (cd scratch/ts-notification-service && mvn -B -o -fae test) && (cd scratch/ts-food-service && mvn -B -o -fae test -Dtest='FoodServiceImplRefundTest,FoodControllerRefundTest' -DfailIfNoTests=false) && (cd ts-rebook-service && mvn -B -o -fae test)`

**Repaired pre-existing tests:**

- `seat.service.SeatServiceImplTest#testDistributeSeat1` — related to `scratch/ts-seat-service/src/main/java/seat/service/SeatServiceImpl.java`: Covers distributeSeat, which this story edits; failed before the edit with ClassCastException from its mock order.
- `seat.service.SeatServiceImplTest#testDistributeSeat2` — related to `scratch/ts-seat-service/src/main/java/seat/service/SeatServiceImpl.java`: Covers distributeSeat, which this story edits; failed before the edit with ClassCastException from its mock order.
- `rebook.service.RebookServiceImplTest#testDipatchSeat` — related to `ts-rebook-service/src/main/java/rebook/service/RebookServiceImpl.java`: Its stub named a URL with port 18898 that the class never calls, so exchange answered null; the stub now matches the real URL. It is in the test class this story rewrites.

## Guidance

**Queries:**

- shared_read design/guidance.md (no resolved task-writing section)
- search_docs: implementation task list conventions coding standards tests definition of done
- shared_read: design/guidance.md
- get_file_components: ts-seat-service@master SeatServiceImpl.java, SeatController.java
- shared_read design/guidance.md (architect's resolved guidance record)
- get_file_components src/main/java/inside_payment/controller/InsidePaymentController.java, service/InsidePaymentService.java, service/InsidePaymentServiceImpl.java (ts-inside-payment-service@master)
- trace_dependencies upstream on InsidePaymentController, InsidePaymentService, InsidePaymentServiceImpl
- get_file_components src/main/java/order/controller/OrderController.java in ts-order-service@master
- trace_dependencies upstream on OrderController, OrderService, OrderServiceImpl, OrderRepository
- search_code: OrderOtherController (ts-order-other-service@master)
- shared_read design/guidance.md (architect's record; no 'How tasks are written here' section)
- search_code 'implements ConsignService' scoped to ts-consign-service@master, ts-rebook-service@master, ts-preserve-service@master, ts-preserve-other-service@master
- get_file_components on ConsignController.java and ConsignServiceImpl.java in ts-consign-service@master
- get_file_components src/main/java/notification/controller/NotificationController.java (ts-notification-service@master)
- get_file_components src/main/java/notification/service/NotificationServiceImpl.java (ts-notification-service@master)
- get_file_components: src/main/java/foodsearch/service/FoodServiceImpl.java (ts-food-service@master)
- get_file_components src/main/java/rebook/service/RebookServiceImpl.java (ts-rebook-service@master)
- trace_dependencies upstream on the changed RebookServiceImpl methods and RebookInfo
- blast_radius_of ts-rebook-service@master upstream

**Sources:**

- ENG@confluence::page.884738 (Guidelines - Engineering Implementation)
- ENG@confluence::page.1671519 (Definition of Done)
- ts-rebook-service/src/main/java/rebook/service/RebookServiceImpl.java
- ts-rebook-service/src/test/java/rebook/service/RebookServiceImplTest.java
- scratch/ts-seat-service/src/test/java/seat/service/SeatServiceImplTest.java
- scratch/ts-seat-service/src/main/java/seat/controller/SeatController.java
- design/guidance.md
- ENG@confluence::page.917505 — Guidelines - Engineering Design (via design/guidance.md)
- design/notes/wire-contracts.md
- scratch/ts-inside-payment-service/src/test/java/inside_payment/service/InsidePaymentServiceImplTest.java
- ENG@confluence::page.917505 (via design/guidance.md)
- scratch/ts-order-service/src/test/java/order/controller/OrderControllerTest.java
- scratch/ts-order-other-service/src/test/java/other/service/OrderOtherServiceImplTest.java
- ts-consign-service@master::consign.service.ConsignServiceImpl.queryByOrderId#2:72fd24
- ENG@confluence::page.917505
- scratch/ts-notification-service/src/main/java/notification/service/NotificationServiceImpl.java
- scratch/ts-food-service/src/main/java/foodsearch/service/FoodServiceImpl.java
- scratch/ts-food-service/src/test/java/adminorder/controller/FoodControllerTest.java
- design/notes/group-move-sequence.md
- notes/S-2.md

**Fallback:** used — `autonomous_agent/guidance/steering/engineering-implementation-guidelines.md`

**Summary:** 6 of this run's 9 per-story plans were grounded in Lorekeeper and 3 fell back to the steering file. Composed by the pipeline from each story's own record. `S-2`: Tasks ordered so each builds on the last, small and independently verifiable, each citing the criteria it fulfils, with explicit tests and coding actions only. Done means cited criteria implemented and tested (unit tests, unhappy paths, mvn test run locally), design honoured with deviations stated, no dead code, TODOs or new dependencies. Code follows the service's existing idioms: RestTemplate.exchange with ParameterizedTypeReference, http://<service-name> hosts, Authorization-only forwarded headers, Lombok DTOs, JUnit4 + Mockito tests. `S-4`: Tasks ordered so each builds on the last, small and independently verifiable, each citing its requirement criteria, with explicit test tasks and coding actions only. Done means cited criteria implemented and tested (unit plus controller tests, unhappy paths, mvn test run locally), no dead code, TODOs or new dependencies. Code follows the service's own style: Response envelope, field @Autowired, JUnit4 with Mockito @InjectMocks and standalone MockMvc. `S-5`: Respect the service's existing layering (controller -> service interface -> impl -> repositories), add no dependency, answer with the estate Response{status,msg,data} envelope at HTTP 200, map every unhappy path to a named answer, and test with the tooling already there (JUnit4 + Mockito + standalone MockMvc). The steering fallback applied only for field budgets and criterion-level citation. `S-6`: design/guidance.md has no resolved tasks-authoring section, so the steering fallback shaped the task list (small ordered tasks citing criteria). Code follows the Engineering standard the architect cites: keep the service's controller/service/repository layering, no new dependency, Response{status,msg,data} envelope with HTTP 200, every unhappy path named; tests use the repo's JUnit4 + Mockito + standalone MockMvc style. `S-7`: Tasks ordered data layer before routes, each small, verifiable and citing its requirements, with explicit tests and coding actions only. Done means cited criteria implemented and tested (unit + controller tests, unhappy paths, mvn test run locally), design honoured, no dead code, TODOs or new dependencies. Tests follow the repo's JUnit4 + Mockito + standalone MockMvc style. `S-8`: Nothing specific to authoring tasks.md was found, so the fallback guidelines applied: small ordered tasks citing criteria, code matching the surrounding style. The architect's record (ENG Guidelines - Engineering Design) adds: keep the service's layering, add no dependency, shape routes and the Response{status,msg,data} envelope like the existing ones; the new method mirrors queryByOrderId and the tests use the existing JUnit4/Mockito/standalone MockMvc setup. `S-9`: design/guidance.md has no resolved task-authoring section; the architect's record (Engineering Design guideline) asks to respect the service's layering, add no dependency, shape routes like the existing ones and map every unhappy path. For task writing the steering fallback applied: small ordered tasks citing criteria, match surrounding code (Lombok DTOs, boolean routes, JUnit4 + Mockito + MockMvc standalone tests), test happy and unhappy paths. `S-10`: Tasks ordered so each builds on the last (service before route), small and independently verifiable, each citing the criteria it fulfils, with explicit test tasks and coding actions only. Done means cited criteria implemented and tested with unit plus controller tests including unhappy paths, mvn test run locally, no dead code or TODOs. Code follows the service's existing idioms: Response envelope, JUnit4 + Mockito + standalone MockMvc. `S-1`: design/guidance.md has no resolved tasks-authoring section; the architect's record of the Engineering standard was followed: keep the service's existing layering (field-injected service, Response{status,msg,data} envelope, Lombok DTOs, JUnit4 + Mockito tests), add no dependency, map every unhappy path to a named refusal, trace each task to criteria. The steering fallback's task-shape rules (small ordered tasks citing criteria, confirm assumed identifiers in source) were applied where the wiki record is silent.