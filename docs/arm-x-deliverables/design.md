# Design Document

## Overview

`POST /api/v1/rebookservice/rebook` becomes a group move: it accepts `orderIds` (a lone `orderId` is a group of one), checks, prices, seats, settles and rewrites every booking, or changes nothing. ts-rebook-service orchestrates; seven services gain one additive seam each. Contracts: `design/notes/wire-contracts.md`; steps and undo: `design/notes/group-move-sequence.md`; code facts read: `design/notes/source-facts.md`.

```mermaid
flowchart TD
  UI[dashboard / API caller] -->|POST /rebook orderIds| RB[ts-rebook-service]
  RB -->|1 load bookings| ORD[(order / order-other)]
  RB -->|3 fares, stops| TRV[travel, route, train]
  RB -->|4 meals, parcels, menu| ADD[food, consign, train-food]
  RB -->|6 POST seats/group, 120 s| SEAT[ts-seat-service holds]
  RB -->|7 account_charge or drawback| PAY[ts-inside-payment-service]
  RB -->|8 PUT group, group/removal| ORD
  RB -->|9 refund-remove add-ons| ADD
  RB -->|10 one message| NOT[ts-notification-service]
```

Text summary: the rebook service reads everything first (bookings, new fares and stops, meals, parcels), asks the seat service once for the whole group and waits at most two minutes, then writes in a fixed order — money, bookings, refunded add-ons — undoing completed writes in reverse if a later one fails, and finally sends one message whose seats and amount equal the response.

Outcomes of the order stores: "every booking of the group is updated or none is" and "a booking keeps its number when it moves between order stores" are produced by two stories, one per repository — S-6 writes ts-order-service (`scratch/ts-order-service/`) and S-7 writes ts-order-other-service (`scratch/ts-order-other-service/`): each adds the transactional group upsert under the carried id and the group removal; S-3 drives them and undoes across the two stores.

Decisions and trade-offs
- **Saga with compensation, not a distributed transaction**: no new infrastructure; an undo that itself fails leaves a logged inconsistency.
- **In-memory seat holds, fair lock per train and date** in the stateless seat service give all-or-none and earliest-first without a database; holds are lost on restart and assume one seat-service instance.
- **Booking number kept** by group upsert/removal routes in both order stores, so insurance, meals and parcels stay attached with no call to ts-assurance-service.
- **Account only**: a new `account_charge` refuses with the shortfall and never reaches ts-payment-service; the excluded card path (`inside_payment/difference`) is left untouched and no longer called by a move.
- **`/rebook/difference` kept, answering a refusal**, so the dashboard and legacy `orderRebook.js` do not break; status 2 is never returned, leaving the dashboard's pay-difference dialog unreachable.
- **No ts-common change**: DTOs are declared per service, keeping 40 importers out of the blast radius.
- Fee rounding: scale 2, HALF_UP (the ask states none).

Assumptions and limits
- The seat-service clock and the rebook clock agree to within seconds.
- The dashboard is not edited: its order list already alerts the move's `msg`, and still moves one booking at a time; selecting several is not built (no screen is named), so a multi-booking move is reachable through the API only.
- Delivery rows already created for a refunded station meal are not withdrawn (ts-delivery-service has no removal message).
- The mandatory eleven-section structure of Guidelines - Engineering Design is carried by the rendered sections plus the three notes (error table, request flow, data models).

## Requirements coverage summary

| Requirement | Stories |
| --- | --- |
| R1.3 | S-1 |
| R1.4 | S-1 |
| R2 | S-1 |
| R5.1 | S-1 |
| R5.2 | S-1 |
| R5.3 | S-1 |
| R8.1 | S-1 |
| R8.2 | S-1 |
| R9.1 | S-1 |
| R9.2 | S-1 |
| R10.4 | S-1 |
| R1 | S-1 |
| R2.5 | S-1 |
| R4 | S-1 |
| R5.4 | S-1 |
| R5.5 | S-1 |
| R6.5 | S-1, S-2 |
| R7 | S-1 |
| R8 | S-1 |
| R9 | S-1 |
| R10.5 | S-1 |
| R4.1 | S-2 |
| R4.2 | S-2 |
| R4.3 | S-2 |
| R7.2 | S-2, S-6, S-7 |
| R8.4 | S-2, S-10 |
| R9.3 | S-2, S-8 |
| R10.1 | S-2, S-9 |
| R3 | S-4 |
| R4.4 | S-4 |
| R6.1 | S-5 |
| R6.2 | S-5 |
| R6.3 | S-5 |
| R6.4 | S-5 |
| R1.1 | S-6, S-7 |
| R1.2 | S-6, S-7 |
| R7.1 | S-6, S-7 |
| R10.2 | S-9 |
| R10.3 | S-9 |
| R8.3 | S-10 |

## Stories

### S-1: Group-move rules and result types in ts-rebook-service

**Requirements:** R1.3, R1.4, R2, R5.1, R5.2, R5.3, R8.1, R8.2, R9.1, R9.2, R10.4, R1, R2.5, R4, R5.4, R5.5, R6.5, R7, R8, R9, R10.5

**Depends on:** S-2

**Priority:** P1 · **Effort:** ~8h

Includes S-3's orchestration. `design/notes/wire-contracts.md`, `design/notes/group-move-sequence.md`.
Add under `rebook/group/rules/` (no Spring/HTTP; takes `java.time.Clock`):
`RefusalReason`: the table's codes; `text(String arg)`: exact text.
`GroupChecks.firstRefusal(List<Order> found, List<String> missingIds, String loginId, Clock clock): Optional<Refusal>`; `Refusal {reason, text, data}`; table order; each check spans the group.
`MoveMath.fee(BigDecimal newFares, Instant bookedDeparture, Clock clock)`, `MoveMath.net(newFares, oldFares, fee, refunds)`: BigDecimal, scale 2 HALF_UP.
`AddOnRules.keepTrainMeal(foodName, menu)`, `keepStationMeal(stationName, stops, from, to)`, `keepParcel(bookedTravelDate, requestDate)`: boolean.
`GroupMoveResult` (note shape), `summary()`: `Moved <n> booking(s) to <tripId> on <date>. Seats: <orderId>=<seatNumber>, ... Fee <fee>. <Charged|Refunded> <amount>.`; `No charge.` when NONE.
Edit:
`RebookInfo`: add `orderIds: List<String>`, default empty.
`RebookServiceImpl.rebook`: ten steps over S-2 clients; source store by `oldTripId` (as `getOrderByRebookInfo`), receiving by `tripId`; status 1 `msg`=`summary()`, `data`=`GroupMoveResult`; status 0 per the table; never status 2. Notification seats, amount, direction: from that result.

Also named by the design: `RebookServiceImpl.payDifference`, `updateOrder`, `createOrder`, `deleteOrder`, `payDifferentMoney`, `drawBackMoney`, `dipatchSeat`, `testRebook`, `testPayDifference`, `RebookController`, `POST`, `/api/v1/rebookservice/rebook`, `reBook`, `/api/v1/rebookservice/rebook/difference`, `/rebook`, `accountId`, `/rebook/difference`, `price`, `travelDate`, `travelTime`, `from/to`, `OTHER_ACCOUNT`.
Callers: `POST /api/v1/rebookservice/rebook` - end user; `POST /api/v1/rebookservice/rebook/difference` - end user; `GET /api/v1/orderservice/order/{orderId}` - ts-rebook-service; `GET /api/v1/orderOtherService/orderOther/{orderId}` - ts-rebook-service; `trip_detail, as getTripAllDetailInformation calls it today` - ts-rebook-service; `routes/{id}, as getRouteByRouteId calls it today` - ts-rebook-service; `trains/byName, as queryTrainTypeByName calls it today` - ts-rebook-service.
Guards: `POST /api/v1/rebookservice/rebook` - every booking carries one `accountId`; non-empty `loginId` must equal it, else OTHER_ACCOUNT; `POST /api/v1/rebookservice/rebook/difference` - writes nothing.

**Assumed (not read):** `edu.fudan.common.entity.Order`, `edu.fudan.common.util.StringUtils.String2Date`, `edu.fudan.common.entity.TripAllDetail`, `rebook.service.RebookServiceImpl.getTripAllDetailInformation`, `rebook.service.RebookServiceImpl.getRouteByRouteId`, `rebook.service.RebookServiceImpl.queryTrainTypeByName`, `rebook.service.RebookServiceImpl.getAuthorizationHeadersFrom`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-rebook-service | POST /api/v1/rebookservice/rebook | push | ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e | end user |
| ts-rebook-service | POST /api/v1/rebookservice/rebook/difference | push | ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifference#2:80361e | end user |
| ts-order-service | GET /api/v1/orderservice/order/{orderId} | pull | ts-rebook-service@master::rebook.service.RebookServiceImpl.getOrderByRebookInfo#2:80361e | — |
| ts-order-other-service | GET /api/v1/orderOtherService/orderOther/{orderId} | pull | ts-rebook-service@master::rebook.service.RebookServiceImpl.getOrderByRebookInfo#2:80361e | — |
| ts-travel-service | trip_detail, as getTripAllDetailInformation calls it today | pull | ts-rebook-service@master::rebook.service.RebookServiceImpl.getTripAllDetailInformation#3:cc802b | — |
| ts-route-service | routes/{id}, as getRouteByRouteId calls it today | pull | ts-rebook-service@master::rebook.service.RebookServiceImpl.getRouteByRouteId#2:778b14 | — |
| ts-train-service | trains/byName, as queryTrainTypeByName calls it today | pull | ts-rebook-service@master::rebook.service.RebookServiceImpl.queryTrainTypeByName#2:778b14 | — |

**Writes under:**

- ts-rebook-service/src/main/java/rebook/group/rules/
- ts-rebook-service/src/test/java/rebook/group/rules/
- ts-rebook-service/src/main/java/rebook/service/
- ts-rebook-service/src/main/java/rebook/entity/RebookInfo.java
- ts-rebook-service/src/main/java/rebook/controller/RebookController.java
- ts-rebook-service/src/test/java/rebook/service/
- ts-rebook-service/src/test/java/rebook/controller/

**Test plan:**

1. R2.1-R2.4: firstRefusal names UNPAID, then ALREADY_CHANGED, then COLLECTED, then TIME_LIMIT for a group failing several; exactly 2 h left passes.
2. R1.3, R1.4, R2.5: mixed departure, missing id and other account each answer status 0 with the table text and no client write method is called.
3. R5: fee is 0 above 48 h and 10% of new fares at exactly 48 h, scale 2 HALF_UP; net sign gives CHARGED, REFUNDED or NONE.
4. R8.1, R8.2, R9.1, R9.2: AddOnRules refund a meal absent from the menu, a station off the new stops and a parcel on another day; keep otherwise.
5. R4.2, R4.3, R1.2: seat TIMEOUT answers SEAT_TIMEOUT with no write; an order upsert failure after a charge refunds the amount, releases the hold, answers MOVE_FAILED.
6. R1.1, R7.2: a two-booking cross-store move upserts the same ids with status 3, then removes them at the source; one notifyGroup equals the response data.

**Measurable done:** A lone orderId and an orderIds group both move or refuse as one unit with the note's texts, a failed write step leaves every earlier write undone, and /rebook/difference always answers status 0.

### S-2: Remote clients for the group move in ts-rebook-service

**Requirements:** R4.1, R4.2, R4.3, R6.5, R7.2, R8.4, R9.3, R10.1

**Depends on:** none

**Priority:** P1 · **Effort:** ~4h

Clients in `rebook/group/client/` over `RestTemplate`; wire DTOs per `design/notes/wire-contracts.md`, none from `rebook.group.rules`; hosts per `RebookServiceImpl.getServiceUrl`; signatures: `shared_conventions`. `HttpHeaders` `Authorization` forwarded; errors or `Response.status` != 1 return the failure value.
`SeatGroupClient.requestSeats`: `SEATED`; `NO_SEATS` on `"Seats not enough"`; `TIMEOUT` on deadline (120 s), `"Seat answer too late"` or error; on deadline `release(requestId)`, late answer dropped.
`AccountClient.charge`: `OK`, `SHORTFALL` (`data` = amount), `FAILED`; `refund`: `false` on failure.
`OrderStoreClient.upsertGroup`/`removeGroup`: `gdStore` true = ts-order-service, else ts-order-other-service.
`AddOnClient`: `findMeal`/`findParcel` `null` if none; `refundMeal` returns meal with `price`; `removeParcel`; `recreateMeal`/`recreateParcel`; `trainMenu` food names or empty.
`NotifyClient`: `findUser` `null`, `notifyGroup` `false` on failure.
Open questions: consign GET carries `price` and all `POST consigns` fields (else `ParcelDto` keeps raw record, `recreateParcel` maps what exists)?

Also named by the design: `http://<service-name>`, `seats/group`, `SeatGroupClient.release`, `DELETE`, `seats/group/{requestId}`, `inside_payment/account_charge`, `PUT`, `<base>/group`, `<base>/group/removal`, `foodservice/orders/{orderId}/refund`, `consigns/order/{id}`, `trainfoods/{tripId}`, `NotifyClient.findUser`, `users/id/{userId}`, `notification/group_changed_success`, `foodservice/orders/{orderId}`.

**Assumed (not read):** `rebook.service.RebookServiceImpl.getServiceUrl`, `edu.fudan.common.util.Response`, `edu.fudan.common.entity.Order`, `consign.entity.ConsignRecord`, `foodsearch.entity.FoodOrder`, `trainFood.entity.TrainFood`, `user.entity.User`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-seat-service | POST /api/v1/seatservice/seats/group | push | ts-seat-service@master::route:POST:/api/v1/seatservice/seats | — |
| ts-seat-service | DELETE /api/v1/seatservice/seats/group/{requestId} | push | ts-seat-service@master::seat.controller.SeatController | — |
| ts-inside-payment-service | POST /api/v1/inside_pay_service/inside_payment/account_charge | push | ts-inside-payment-service@master::route:POST:/api/v1/inside_pay_service/inside_payment/difference | — |
| ts-inside-payment-service | GET /api/v1/inside_pay_service/inside_payment/drawback/{userId}/{money} | push | ts-inside-payment-service@master::route:GET:/api/v1/inside_pay_service/inside_payment/drawback/{userId}/{money} | — |
| ts-order-service | PUT /api/v1/orderservice/order/group | push | ts-order-service@master::route:PUT:/api/v1/orderservice/order | — |
| ts-order-service | POST /api/v1/orderservice/order/group/removal | push | ts-order-service@master::route:DELETE:/api/v1/orderservice/order/{orderId} | — |
| ts-order-other-service | PUT /api/v1/orderOtherService/orderOther/group | push | ts-order-other-service@master::route:PUT:/api/v1/orderOtherService/orderOther | — |
| ts-order-other-service | POST /api/v1/orderOtherService/orderOther/group/removal | push | ts-order-other-service@master::route:DELETE:/api/v1/orderOtherService/orderOther/{orderId} | — |
| ts-food-service | GET /api/v1/foodservice/orders/{orderId} | pull | ts-food-service@master::route:GET:/api/v1/foodservice/orders/{orderId} | — |
| ts-food-service | DELETE /api/v1/foodservice/orders/{orderId}/refund | push | ts-food-service@master::route:DELETE:/api/v1/foodservice/orders/{orderId} | — |
| ts-food-service | POST /api/v1/foodservice/orders | push | ts-food-service@master::route:POST:/api/v1/foodservice/orders | — |
| ts-consign-service | GET /api/v1/consignservice/consigns/order/{id} | pull | ts-consign-service@master::route:GET:/api/v1/consignservice/consigns/order/{id} | — |
| ts-consign-service | DELETE /api/v1/consignservice/consigns/order/{id} | push | ts-consign-service@master::route:GET:/api/v1/consignservice/consigns/order/{id} | — |
| ts-consign-service | POST /api/v1/consignservice/consigns | push | ts-consign-service@master::route:POST:/api/v1/consignservice/consigns | — |
| ts-train-food-service | GET /api/v1/trainfoodservice/trainfoods/{tripId} | pull | ts-train-food-service@master::route:GET:/api/v1/trainfoodservice/trainfoods/{tripId} | — |
| ts-user-service | GET /api/v1/userservice/users/id/{userId} | pull | ts-user-service@master::route:GET:/api/v1/userservice/users/id/{userId} | — |
| ts-notification-service | POST /api/v1/notifyservice/notification/group_changed_success | push | ts-notification-service@master::route:POST:/api/v1/notifyservice/notification/order_changed_success | — |

**Writes under:**

- ts-rebook-service/src/main/java/rebook/group/client/
- ts-rebook-service/src/test/java/rebook/group/client/

**Test plan:**

1. R4.1: requestSeats returns SEATED with the seats of a status 1 answer received inside the deadline.
2. R4.2, R4.3: with a 50 ms deadline and a slower RestTemplate stub, requestSeats returns TIMEOUT, sends release, and the late answer is not returned.
3. R6.5: charge maps status 0 with data "12.50" to SHORTFALL 12.50 and a thrown RestClientException to FAILED.
4. R7.2: upsertGroup(false, orders) sends PUT to the orderOther group URL with the orders' ids unchanged in the body.
5. R8.4, R9.3: refundMeal and removeParcel send DELETE to the note's URLs and return the removed record; a status 0 answer returns null.
6. R10.1: notifyGroup posts one GroupNotifyInfo and returns false when the route answers false or the call throws.

**Measurable done:** Each client method sends exactly the route of the wire-contracts note with the caller's Authorization and maps success, refusal and transport failure to its stated value without throwing.

### S-4: All-or-none group seat allocation with holds in ts-seat-service

**Requirements:** R3, R4.4

**Depends on:** none

**Priority:** P1 · **Effort:** ~4h

Wire shapes, texts and limits: the ts-seat-service section of `design/notes/wire-contracts.md`. Repository root: `scratch/ts-seat-service/`.

Add:
- `seat/entity/GroupSeatRequest`, `GroupPassenger`, `GroupSeatResult`, `HeldSeat` (declared here, not in ts-common).
- `seat/service/SeatHoldRegistry` (Spring component, in memory, `java.time.Clock` injectable): `lockFor(trainNumber, travelDate)` returns one fair `ReentrantLock` per pair; `hold(requestId, trainNumber, travelDate, seatNos, expiresAtMs)`; `release(requestId)`; `heldSeats(trainNumber, travelDate): Set<Integer>`, dropping expired holds on read.
- `SeatService.distributeGroup(GroupSeatRequest, HttpHeaders): Response` and `SeatService.releaseGroup(String requestId): Response`, implemented in `SeatServiceImpl`.
- `SeatController`: `POST /api/v1/seatservice/seats/group`, `DELETE /api/v1/seatservice/seats/group/{requestId}`.

`distributeGroup`:
- Takes the pair's lock.
- Reads sold tickets once, as `distributeSeat` does. A seat number in 1..`totalNum` is free for a passenger when not under a live hold and `distributeSeat`'s existing rule would hand it out for that passenger's `startStation`.
- Every passenger gets a distinct free seat, or nobody: too few free seats answers status 0 `"Seats not enough"`, nothing held.
- Allocation finishing at or after `requestedAt + 120000` ms: status 0 `"Seat answer too late"`, nothing held.
- Otherwise holds the seats under `requestId` until release or `requestedAt + 300000` ms; status 1 with `{requestId, seats}`. A repeated `requestId` with a live hold answers that hold again.
- Empty `passengers` or blank `requestId`: status 0 `"Invalid group request"`.

`releaseGroup`: status 1 whether or not a hold existed.

Edit `SeatServiceImpl.distributeSeat`: never returns a seat number under a live hold of the same train and date; `Response<Ticket>` shape and messages unchanged. `getLeftTicketOfInterval` untouched.

Also named by the design: `SeatServiceImplTest`, `testDistributeSeat1`, `testDistributeSeat2`.
Callers: `POST /api/v1/seatservice/seats/group` - ts-rebook-service; `DELETE /api/v1/seatservice/seats/group/{requestId}` - ts-rebook-service; `POST /api/v1/seatservice/seats` - services only, its existing callers, unchanged here (names not recorded: open question); `sold tickets of a train and date, read as distributeSeat reads them today` - ts-seat-service itself.

**Assumed (not read):** `edu.fudan.common.entity.Seat`, `edu.fudan.common.entity.Ticket`, `seat.service.SeatService`, `seat.service.SeatServiceImpl.isContained`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-seat-service | POST /api/v1/seatservice/seats/group | push | ts-seat-service@master::route:POST:/api/v1/seatservice/seats | ts-rebook-service |
| ts-seat-service | DELETE /api/v1/seatservice/seats/group/{requestId} | push | ts-seat-service@master::seat.controller.SeatController | ts-rebook-service |
| ts-seat-service | POST /api/v1/seatservice/seats | push | ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49 | — |
| ts-order-service | sold tickets of a train and date, read as distributeSeat reads them today | pull | ts-order-service@master::route:POST:/api/v1/orderservice/order/tickets | — |
| ts-order-other-service | sold tickets of a train and date, read as distributeSeat reads them today | pull | ts-order-other-service@master::route:POST:/api/v1/orderOtherService/orderOther/tickets | — |

**Writes under:**

- scratch/ts-seat-service/src/main/java/seat/
- scratch/ts-seat-service/src/test/java/seat/

**Test plan:**

1. R3.1: three passengers on a train with three free seats get status 1 and three distinct seatNo, none among sold tickets.
2. R3.2: three passengers with two free seats get status 0 "Seats not enough" and heldSeats stays empty.
3. R3.3: two concurrent requests for the last two seats, queued on the pair's lock in order, seat the first and refuse the second.
4. R4.4: with the clock at requestedAt + 120000 the answer is status 0 "Seat answer too late" and heldSeats is empty.
5. R3.1: distributeSeat never returns a seat number under a live hold; after releaseGroup or expiry at +300000 ms it may.
6. R4.4: DELETE seats/group/{requestId} answers status 1 for a known and for an unknown requestId.

**Measurable done:** A group request holds one distinct seat per passenger or none, in arrival order per train and date, holds nothing when answered late, and distributeSeat skips live holds.

### S-5: Account-only charge with shortfall refusal in ts-inside-payment-service

**Requirements:** R6.1, R6.2, R6.3, R6.4

**Depends on:** none

**Priority:** P1 · **Effort:** ~2h

Wire contract: `design/notes/wire-contracts.md`, section ts-inside-payment-service. Paths under `scratch/ts-inside-payment-service/`.

Add, `payDifference` untouched:
- `InsidePaymentController`: `POST /api/v1/inside_pay_service/inside_payment/account_charge`, body `PaymentInfo` (`userId`, `orderId`, `price`; `tripId` ignored), HTTP 200 with `Response`.
- `InsidePaymentService` / `InsidePaymentServiceImpl`: `Response accountCharge(PaymentInfo info, HttpHeaders headers)`.

Behaviour:
- Balance = sum `Money.money` (`addMoneyRepository.findByUserId`) - sum `Payment.price` (`paymentRepository.findByUserId`), not `queryAccount(String, HttpHeaders)`; no rows = 0.
- `price` null, not a decimal, or <= 0: status 0, msg `Invalid price`, data null, nothing saved.
- balance >= price: save one `Payment` (`userId`, `orderId`, `price`, `PaymentType.D`); status 1, msg `Charge Success`, data null.
- balance < price: nothing saved; status 0, msg `Balance short by <shortfall>`, data `"<shortfall>"`; shortfall = price - balance, scale 2, HALF_UP, plain string.
- No `restTemplate`, no ts-payment-service, no order status set.
- Two concurrent charges cannot both pass on one balance.
- Refund (R6.2): existing `drawBack`, unchanged (`MoneyType.D`).

Caller: ts-rebook-service (S-3), forwarding `Authorization`.
Guards: `account_charge` - role USER or ADMIN, existing rule on `/api/v1/inside_pay_service/**`; `userId` ownership checked by ts-rebook-service.

Open questions:
- Does `inside_payment.config.SecurityConfig` cover the sub-path by prefix? If per-path, add `account_charge` with the roles of `/inside_payment/difference`.

Also named by the design: `BigDecimal`.

**Assumed (not read):** `inside_payment.config.SecurityConfig`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-inside-payment-service | POST /api/v1/inside_pay_service/inside_payment/account_charge | push | ts-inside-payment-service@master::inside_payment.controller.InsidePaymentController.payDifference#2:219b47 | ts-rebook-service |
| ts-inside-payment-service | GET /api/v1/inside_pay_service/inside_payment/drawback/{userId}/{money} | push | ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl.drawBack#3:613c61 | ts-rebook-service |
| ts-inside-payment-service | InsidePaymentServiceImpl.queryAccount(HttpHeaders) balance rule | pull | ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl.queryAccount#1:0a026b | — |

**Writes under:**

- scratch/ts-inside-payment-service/src/main/java/inside_payment/
- scratch/ts-inside-payment-service/src/test/java/inside_payment/

**Test plan:**

1. R6.1: money 100.00, payments 30.00, price 70.00 -> status 1 and one Payment saved with type D, the userId, orderId and price.
2. R6.4: money 100.00, payments 30.00, price 70.01 -> status 0, msg `Balance short by 0.01`, data `0.01`, no save.
3. R6.3: on both the covered and the short charge, the mocked RestTemplate has no interaction.
4. R6.4: price `abc`, `0`, `-5` and null each answer status 0 `Invalid price` with data null and no save.
5. R6.2: `drawBack` for a known user saves one Money of type D with the amount and answers status 1.
6. R6.1: controller test - POST account_charge with a JSON body answers 200 and the service's Response.

**Measurable done:** A covered charge saves exactly one type-D Payment; a short one saves nothing and answers the shortfall as data; neither touches RestTemplate; payDifference behaves as before.

### S-6: Group upsert and removal keeping booking numbers in ts-order-service

**Requirements:** R1.1, R1.2, R7.1, R7.2

**Depends on:** none

**Priority:** P1 · **Effort:** ~3h

Contract: `design/notes/wire-contracts.md` (order section), `design/notes/source-facts.md`. Paths under `scratch/ts-order-service/src/`.

- `OrderController`: `PUT /api/v1/orderservice/order/group` body `Order[]`; `POST /api/v1/orderservice/order/group/removal` body `String[]`; HTTP 200 `Response`.
- `OrderService`/`OrderServiceImpl`: `Response saveGroup(List<Order> orders, HttpHeaders headers)`, `Response removeGroup(List<String> orderIds, HttpHeaders headers)`.
- Bean `order.service.OrderGroupStore`: `List<Order> upsertAll(List<Order>)`, `List<String> removeAll(List<String>)`; `@Transactional`, throw on any failure.
- `OrderRepository`: `insertWithId(...)`, `@Modifying` native insert into `orders`, all `Order` columns, `id` included.
- `saveGroup`: null/empty list (`empty group`), null/blank id (`missing id`), repeated id (`duplicate id`) -> status 0 `Group Save Failed: <reason>`, data null, store not called. Else `upsertAll`: existing id -> `save`, absent -> `insertWithId`; status 1 `Group Save Success`, data = stored orders, ids as sent. Throw -> status 0 `Group Save Failed: <message>`, nothing stored.
- `removeGroup`: null/empty -> status 1; absent ids skipped; status 1 `Group Removal Success`, data = ids removed. Throw -> status 0 `Group Removal Failed: <message>`, nothing removed.
- Existing routes and `create` unchanged.

Callers: ts-rebook-service (S-3).
Guards: `PUT /order/group`, `POST /order/group/removal` - none, open like `/order/status/{orderId}/{status}`; ts-rebook-service verifies ownership first.

Open questions:
- `order.config.SecurityConfig`: `/order/group` sub-paths under `permitAll`? If not, rule of `GET /order/status/**`.
- No test database: rollback asserted as an exception leaving the `@Transactional` method.

Also named by the design: `jpa-uuid`, `deleteById`.

**Assumed (not read):** `order.config.SecurityConfig`, `order.service.OrderServiceImpl.saveChanges`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-order-service | PUT /api/v1/orderservice/order/group | push | ts-order-service@master::order.controller.OrderController.saveOrderInfo#2:c18e87 | ts-rebook-service |
| ts-order-service | POST /api/v1/orderservice/order/group/removal | push | ts-order-service@master::order.controller.OrderController.deleteOrder#2:778b14 | ts-rebook-service |

**Writes under:**

- scratch/ts-order-service/src/main/java/order/
- scratch/ts-order-service/src/test/java/order/

**Test plan:**

1. R7.1: `upsertAll` of an id present in the mocked repository calls `save` with that id and returns it unchanged.
2. R7.2: `upsertAll` of an absent id calls `insertWithId` with the carried id and never `save` for it.
3. R1.2: `upsertAll` whose second write throws lets the exception out; `saveGroup` then answers status 0 with data null.
4. R1.2: `saveGroup` with an empty list, a blank id or a repeated id answers status 0 and never calls the store.
5. R1.1: `removeGroup` of one present and one absent id deletes only the present one and answers status 1 with it.
6. R1.1: controller test - PUT /order/group and POST /order/group/removal answer 200 with the service's Response.

**Measurable done:** A group of orders is stored under the ids it carries through one transactional call, absent ids by `insertWithId`; any failure answers status 0; removal skips absent ids.

### S-7: Group upsert and removal keeping booking numbers in ts-order-other-service

**Requirements:** R1.1, R1.2, R7.1, R7.2

**Depends on:** none

**Priority:** P1 · **Effort:** ~3h

Wire contract: `design/notes/wire-contracts.md`, order section; id-generator fact: `design/notes/source-facts.md`. All paths under `scratch/ts-order-other-service/src/`. Same contract as the ts-order-service story, in package `other` on table `orders_other`.

Add:
- `OrderOtherController`: `PUT /api/v1/orderOtherService/orderOther/group` body `Order[]`; `POST /api/v1/orderOtherService/orderOther/group/removal` body `String[]`. HTTP 200 with `Response`.
- `OrderOtherService` / `OrderOtherServiceImpl`: `Response saveGroup(List<Order> orders, HttpHeaders headers)`, `Response removeGroup(List<String> orderIds, HttpHeaders headers)`.
- New bean `other.service.OrderOtherGroupStore`: `List<Order> upsertAll(List<Order>)` and `List<String> removeAll(List<String>)`, each `@Transactional`, each throwing on any failure; a separate bean so the transaction applies.
- `OrderOtherRepository`: `insertWithId(...)`, a `@Modifying` native insert into `orders_other` of every column of `other.entity.Order`, `id` included.

Behaviour:
- `saveGroup`: status 0 `Group Save Failed: <reason>`, data null, store never called, when the list is null/empty (`empty group`), an `id` is null/blank (`missing id`) or repeated (`duplicate id`). Otherwise `upsertAll`: an id already in the table is overwritten through `save`; an absent id goes through `insertWithId`, never `save` - the `jpa-uuid` generator would replace the carried id. Success: status 1 `Group Save Success`, data = the stored orders, ids as sent. A throw from the store: status 0 `Group Save Failed: <message>`, nothing stored.
- `removeGroup`: null/empty list -> status 1, nothing removed. Absent ids are skipped (check before `deleteById`). Success: status 1 `Group Removal Success`, data = ids removed. A throw: status 0 `Group Removal Failed: <message>`, nothing removed.
- Existing routes and `create` are unchanged.

Callers: ts-rebook-service (S-3).
Guards: `PUT /orderOther/group`, `POST /orderOther/group/removal` - no check of their own, open like the other `/orderOther/**` routes; ts-rebook-service verifies every booking belongs to the caller before it calls.

Open questions:
- Does `other.config.SecurityConfig` put `/orderOther/**` under `permitAll` before its role rules? If not, give the two sub-paths the rule of `GET /orderOther/status/**`.

Also named by the design: `JpaRepository<Order`, `OrderRepository`, `existsById`.

**Assumed (not read):** `other.config.SecurityConfig`, `other.repository.OrderOtherRepository`, `other.service.OrderOtherServiceImpl`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-order-other-service | PUT /api/v1/orderOtherService/orderOther/group | push | ts-order-other-service@master::other.controller.OrderOtherController.saveOrderInfo#2:c18e87 | ts-rebook-service |
| ts-order-other-service | POST /api/v1/orderOtherService/orderOther/group/removal | push | ts-order-other-service@master::other.controller.OrderOtherController.deleteOrder#2:778b14 | ts-rebook-service |

**Writes under:**

- scratch/ts-order-other-service/src/main/java/other/
- scratch/ts-order-other-service/src/test/java/other/

**Test plan:**

1. R7.1: `upsertAll` of an id present in the mocked repository calls `save` with that id and returns it unchanged.
2. R7.2: `upsertAll` of an absent id calls `insertWithId` with the carried id and never `save` for it.
3. R1.2: `upsertAll` whose second write throws lets the exception out; `saveGroup` then answers status 0 with data null.
4. R1.2: `saveGroup` with an empty list, a blank id or a repeated id answers status 0 and never calls the store.
5. R1.1: `removeGroup` of one present and one absent id deletes only the present one and answers status 1 with it.
6. R1.1: controller test - PUT /orderOther/group and POST /orderOther/group/removal answer 200 with the service's Response.

**Measurable done:** A group of orders is stored in `orders_other` under the ids it carries through one transactional call, absent ids by `insertWithId`; any failure answers status 0; removal skips absent ids.

### S-8: Remove a refunded parcel by booking in ts-consign-service

**Requirements:** R9.3

**Depends on:** none

**Priority:** P1 · **Effort:** ~1h

Add to `scratch/ts-consign-service` (contract: `design/notes/wire-contracts.md`, section ts-consign-service):

- `ConsignController`: `DELETE /api/v1/consignservice/consigns/order/{id}` -> `deleteByOrderId(@PathVariable String id, @RequestHeader HttpHeaders headers)`; `id` parsed with `UUID.fromString`; HTTP 200 with the service `Response`.
- `ConsignService` / `ConsignServiceImpl`: `Response deleteByOrderId(UUID orderId, HttpHeaders headers)`.
  - found (`repository.findByOrderId(orderId.toString())`): removed via inherited `CrudRepository.delete`; status 1, msg `"Delete consign by order id success"`, `data` = the removed `ConsignRecord`.
  - none: status 0, msg `"No Content according to order id"`, `data` null.
- Calls no other service. No new repository method; `SecurityConfig`, `ConsignRecord`, existing routes unchanged.
- Tests: `ConsignControllerTest`, `ConsignServiceImplTest`.

Caller: ts-rebook-service (step 9 of `design/notes/group-move-sequence.md`), forwards the passenger's `Authorization` header.
Guard: existing rule `/api/v1/consignservice/**`, role USER or ADMIN; ownership checked by ts-rebook-service.

Also named by the design: `queryByOrderId`, `price`.

**Assumed (not read):** `consign.repository.ConsignRepository`, `consign.entity.ConsignRecord`, `consign.config.SecurityConfig`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-consign-service | DELETE /api/v1/consignservice/consigns/order/{id} | push | ts-consign-service@master::consign.controller.ConsignController | ts-rebook-service |
| ts-consign-service | ConsignServiceImpl.queryByOrderId(UUID orderId, HttpHeaders headers) | pull | ts-consign-service@master::consign.service.ConsignServiceImpl.queryByOrderId#2:72fd24 | — |

**Writes under:**

- scratch/ts-consign-service/src/main/java/consign/
- scratch/ts-consign-service/src/test/java/consign/

**Test plan:**

1. R9.3: service with a record for the order calls `repository.delete(record)` once and returns status 1 with that record as `data`.
2. R9.3: service with no record returns status 0 `No Content according to order id`, `data` null, and never calls `delete`.
3. R9.3: service removal never touches `RestTemplate` (no price-service call).
4. R9.3: MockMvc `DELETE /api/v1/consignservice/consigns/order/{uuid}` answers 200 with the service's `Response` body.

**Measurable done:** After the DELETE for a booking that has a parcel, the service answers status 1 with the removed record and its price, and a lookup by that order id finds none; with no parcel it answers status 0 and removes nothing.

### S-9: One group-changed message in ts-notification-service

**Requirements:** R10.1, R10.2, R10.3

**Depends on:** none

**Priority:** P1 · **Effort:** ~2h

Add to `scratch/ts-notification-service`, beside `order_changed_success` / `orderChangedSuccess` (contract: `design/notes/wire-contracts.md`, section ts-notification-service):

- `notification/entity/GroupNotifyInfo.java` (plain DTO, not persisted): `email`, `username`, `trainNumber`, `date`, `startTime`, `amount` (decimal string, scale 2), `direction` (`CHARGED` | `REFUNDED` | `NONE`), `seats: List<GroupSeat>`; `notification/entity/GroupSeat.java`: `orderNumber`, `seatClass`, `seatNumber` (all String).
- `NotificationController`: `POST /api/v1/notifyservice/notification/group_changed_success` -> `boolean group_changed_success(@RequestBody GroupNotifyInfo info, @RequestHeader HttpHeaders headers)`.
- `NotificationService` / `NotificationServiceImpl`: `boolean groupChangedSuccess(GroupNotifyInfo info, HttpHeaders headers)`.
  - `seats` null or empty, or `email` null or blank: return `false`, `MailService` not called.
  - otherwise build one `Mail` as `orderChangedSuccess` does (same sender), to `info.email`, subject `Group Order Changed Success`, model keys `username`, `trainNumber`, `date`, `startTime`, `seats`, `amount`, `direction`; call `mailService.sendEmail(mail, "group_changed_success.ftl")` exactly once; `true` when it returns, `false` (logged at ERROR) when it throws.
- `src/main/resources/templates/group_changed_success.ftl`: greeting, train/date/time, one line per seat showing `orderNumber`, `seatClass`, `seatNumber`, then one amount sentence: `CHARGED` -> `Amount charged: <amount>`, `REFUNDED` -> `Amount refunded: <amount>`, `NONE` -> `No amount was charged or refunded.`
- `order_changed_success`, `NotifyInfo`, `RabbitReceive` and `SecurityConfig` unchanged. Tests go in the existing `NotificationControllerTest` / `NotificationServiceImplTest`; the template test renders the `.ftl` with a Freemarker `Configuration` loaded from the classpath `templates/` directory.

Callers: ts-rebook-service, once per successful move (step 10 of `design/notes/group-move-sequence.md`); never on a refusal.
Guards: `POST /notification/group_changed_success` - existing `permitAll` on `/api/v1/notifyservice/**`, as its sibling routes; it changes no stored record.

Open questions:
- Is Freemarker constructible in a unit test without the Spring context?

Also named by the design: `ArgumentCaptor`, `<#list`.

**Assumed (not read):** `notification.service.MailService`, `notification.entity.Mail`, `notification.config.SecurityConfig`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-notification-service | POST /api/v1/notifyservice/notification/group_changed_success | push | ts-notification-service@master::notification.controller.NotificationController.order_changed_success#2:f507d9 | ts-rebook-service |
| ts-notification-service | NotificationServiceImpl.orderChangedSuccess(NotifyInfo info, HttpHeaders headers) | pull | ts-notification-service@master::notification.service.NotificationServiceImpl.orderChangedSuccess#2:f507d9 | — |

**Writes under:**

- scratch/ts-notification-service/src/main/java/notification/
- scratch/ts-notification-service/src/main/resources/templates/group_changed_success.ftl
- scratch/ts-notification-service/src/test/java/notification/

**Test plan:**

1. R10.1: three seats in one `GroupNotifyInfo` call `mailService.sendEmail` exactly once with `group_changed_success.ftl`; result `true`.
2. R10.2: the rendered template for three seats contains each `orderNumber` with its `seatNumber` and `seatClass`.
3. R10.3: rendered text states `Amount charged: 12.50` for CHARGED, `Amount refunded: 12.50` for REFUNDED, the no-amount sentence for NONE.
4. R10.1: empty `seats` or blank `email` returns `false` and `sendEmail` is never called.
5. R10.1: `sendEmail` throwing returns `false`.
6. R10.1: MockMvc POST `/notification/group_changed_success` with a JSON body answers 200 `true`.

**Measurable done:** One POST with N seats hands exactly one mail to `MailService` whose rendered body lists all N booking numbers with their seats and the amount with its direction; empty seats or blank email sends none.

### S-10: Refund-removal of a booking's meal in ts-food-service

**Requirements:** R8.3, R8.4

**Depends on:** none

**Priority:** P1 · **Effort:** ~1h

Add to `scratch/ts-food-service`, beside `deleteFoodOrder` (`design/notes/wire-contracts.md`):
- `FoodController`: `DELETE /api/v1/foodservice/orders/{orderId}/refund` -> `refundFoodOrder(@PathVariable String orderId, @RequestHeader HttpHeaders headers)`; HTTP 200, `Response`, no `@ResponseStatus(ACCEPTED)`.
- `FoodService` / `FoodServiceImpl`: `Response refundFoodOrder(String orderId, HttpHeaders headers)`.
  - found via `foodOrderRepository.findByOrderId(orderId)`: removed; status 1, `"Success."`, `data` = removed `FoodOrder` (`price` = refund; `foodType`, `stationName`, `storeName`, `foodName` intact).
  - none: status 0, `"Order Id Is Non-Existent."`, `data` null.
  - no `RabbitSend`, no other service.
- Unchanged: `deleteFoodOrder` + route, `GET /orders/{orderId}`, `POST /orders`, `SecurityConfig`, `FoodOrder`. R8.3 kept meal: route not called.
- New tests: `src/test/java/foodsearch/`, not `src/test/java/adminorder/`.
Callers: ts-rebook-service (`design/notes/group-move-sequence.md` step 9).
Guards: `/api/v1/foodservice/**` is `permitAll`.
Open questions:
- `deleteFoodOrderByOrderId(orderId)` in the `FoodServiceImpl` transaction? Else `CrudRepository.delete(foodOrder)`.

**Assumed (not read):** `foodsearch.repository.FoodOrderRepository`, `foodsearch.mq.RabbitSend`, `foodsearch.entity.FoodOrder`, `foodsearch.config.SecurityConfig`

**Integration points:**

| Service | API | Direction | Evidence | Caller |
| --- | --- | --- | --- | --- |
| ts-food-service | DELETE /api/v1/foodservice/orders/{orderId}/refund | push | ts-food-service@master::foodsearch.controller.FoodController | ts-rebook-service |
| ts-food-service | FoodServiceImpl.deleteFoodOrder(String orderId, HttpHeaders headers) | pull | ts-food-service@master::foodsearch.service.FoodServiceImpl.deleteFoodOrder#2:778b14 | — |

**Writes under:**

- scratch/ts-food-service/src/main/java/foodsearch/
- scratch/ts-food-service/src/test/java/foodsearch/

**Test plan:**

1. R8.4: service with a food order for the booking deletes by that order id once and returns status 1 with the order and its `price` as `data`.
2. R8.4: service with no food order returns status 0 `Order Id Is Non-Existent.`, `data` null, and deletes nothing.
3. R8.4: refund-removal never calls `RabbitSend.send`.
4. R8.3: `deleteFoodOrder` on the same mocks still answers status 1 with `data` null (existing contract kept).
5. R8.4: MockMvc `DELETE /api/v1/foodservice/orders/{uuid}/refund` answers 200 with the service's `Response` body.

**Measurable done:** The refund DELETE for a booking with a meal answers status 1 with the removed `FoodOrder` and its price, publishes nothing, and a later read by that booking finds no meal; without a meal it answers status 0.

## Shared conventions

| Name | Kind | Value | Owner | Shared with |
| --- | --- | --- | --- | --- |
| GroupMoveResult | data_shape | GroupMoveResult {tripId, date, seats:[{orderId, seatClass, seatNumber}], fee, amount, direction: CHARGED\|REFUNDED\|NONE}; money = decimal string, scale 2 | S-1 | every story |
| SeatGroupClient | interface | SeatAnswer requestSeats(GroupSeatRequest req, HttpHeaders h); void release(String requestId, HttpHeaders h); SeatAnswer {outcome: SEATED\|NO_SEATS\|TIMEOUT, seats: List<HeldSeat{orderId, seatNo}>} | S-2 | S-1 |
| AccountClient | interface | ChargeAnswer charge(String userId, String orderId, String price, HttpHeaders h); boolean refund(String userId, String money, HttpHeaders h); ChargeAnswer {outcome: OK\|SHORTFALL\|FAILED, shortfall: String} | S-2 | S-1 |
| OrderStoreClient | interface | boolean upsertGroup(boolean gdStore, List<Order> orders, HttpHeaders h); boolean removeGroup(boolean gdStore, List<String> orderIds, HttpHeaders h) | S-2 | S-1 |
| AddOnClient | interface | MealDto findMeal(String orderId, HttpHeaders h); MealDto refundMeal(String orderId, HttpHeaders h); boolean recreateMeal(MealDto m, HttpHeaders h); ParcelDto findParcel(String orderId, HttpHeaders h); ParcelDto removeParcel(String orderId, HttpHeaders h); boolean recreateParcel(ParcelDto p, HttpHeaders h); List<String> trainMenu(String tripId, HttpHeaders h) | S-2 | S-1 |
| NotifyClient | interface | UserDto findUser(String userId, HttpHeaders h); boolean notifyGroup(GroupNotifyInfo info, HttpHeaders h); UserDto {userName, email} | S-2 | S-1 |
| seatsGroupRoute | data_shape | POST /api/v1/seatservice/seats/group {requestId, requestedAt, travelDate, trainNumber, seatType, totalNum, stations, passengers:[{orderId, startStation, destStation}]} -> status 1 data {requestId, seats:[{orderId, seatNo}]} \| status 0 "Seats not enough" \| status 0 "Seat answer too late" | S-4 | S-2 |
| accountChargeRoute | interface | POST /api/v1/inside_pay_service/inside_payment/account_charge {userId, orderId, price} -> Response: 1 "Charge Success" \| 0 "Balance short by <shortfall>" data "<shortfall>" \| 0 "Invalid price" data null | S-5 | S-3 |
| orderGroupRoutes | interface | PUT /api/v1/orderservice/order/group Order[] -> Response 1 "Group Save Success" data Order[] \| 0; POST /api/v1/orderservice/order/group/removal String[] -> Response 1 "Group Removal Success" data String[] \| 0 | S-6 | S-3 |
| orderOtherGroupRoutes | interface | PUT /api/v1/orderOtherService/orderOther/group Order[] -> Response 1 "Group Save Success" data Order[] \| 0; POST /api/v1/orderOtherService/orderOther/group/removal String[] -> Response 1 "Group Removal Success" data String[] \| 0 | S-7 | S-3 |

## Blast radius

**Changed:**

- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifference#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.checkTime#2:5ea12c
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#5:856b63
- ts-rebook-service@master::rebook.service.RebookServiceImpl.createOrder#3:07f7d1
- ts-rebook-service@master::rebook.service.RebookServiceImpl.deleteOrder#3:613c61
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifferentMoney#5:708b79
- ts-rebook-service@master::rebook.entity.RebookInfo
- ts-rebook-service@master::route:POST:/api/v1/rebookservice/rebook
- ts-rebook-service@master::route:POST:/api/v1/rebookservice/rebook/difference
- ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49

**Traced:**

- ts-rebook-service@master::route:POST:/api/v1/rebookservice/rebook
- ts-rebook-service@master::route:POST:/api/v1/rebookservice/rebook/difference
- ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifference#2:80361e
- ts-rebook-service@master::rebook.service.RebookServiceImpl.checkTime#2:5ea12c
- ts-rebook-service@master::rebook.service.RebookServiceImpl.updateOrder#5:856b63
- ts-rebook-service@master::rebook.service.RebookServiceImpl.createOrder#3:07f7d1
- ts-rebook-service@master::rebook.service.RebookServiceImpl.deleteOrder#3:613c61
- ts-rebook-service@master::rebook.service.RebookServiceImpl.payDifferentMoney#5:708b79
- ts-rebook-service@master::rebook.controller.RebookController.payDifference#2:80361e
- ts-rebook-service@master::rebook.entity.RebookInfo
- ts-seat-service@master::seat.service.SeatServiceImpl.distributeSeat#2:90dc49
- ts-seat-service@master::seat.service.SeatService.distributeSeat#2:90dc49
- ts-seat-service@master::seat.controller.SeatController.create#2:90dc49
- ts-seat-service@master::route:POST:/api/v1/seatservice/seats
- ts-ui-dashboard@master::static.assets.js.client_order_list.reBook#3

**Impacts:**

| Component | Service | Files | Effect | Repaired by (story) |
| --- | --- | --- | --- | --- |
| ts-rebook-service@master::rebook.service.RebookServiceImplTest.testRebook#0 | ts-rebook-service | ts-rebook-service/src/test/java/rebook/service/RebookServiceImplTest.java | Its mocked single-order replies and asserted Response no longer match a group move that settles in one step and never answers status 2. | S-1 |
| ts-rebook-service@master::rebook.service.RebookServiceImplTest.testPayDifference#0 | ts-rebook-service | ts-rebook-service/src/test/java/rebook/service/RebookServiceImplTest.java | Asserts the old pay-difference success; payDifference now always answers a status 0 refusal and calls nothing. | S-1 |
| ts-rebook-service@master::rebook.controller.RebookControllerTest.testRebook#0 | ts-rebook-service | ts-rebook-service/src/test/java/rebook/controller/RebookControllerTest.java | RebookInfo fixture and expected body need orderIds and the new result shape. | S-1 |
| ts-ui-dashboard@master::static.assets.js.client_order_list.reBook#3 | ts-ui-dashboard | — | Reads status 2 and then posts /rebook/difference; the route is kept and status 2 is never answered, so the function keeps working with orderId alone and alerts the new msg — repaired on the changed side. | S-1 |
| ts-seat-service@master::seat.service.SeatServiceImplTest.testDistributeSeat1#0 | ts-seat-service | scratch/ts-seat-service/src/test/java/seat/service/SeatServiceImplTest.java | SeatServiceImpl gains a hold-registry collaborator that the test setup must provide (testDistributeSeat2 likewise). | S-4 |

**Summary:** Changed: the rebook service's rebook/payDifference path and RebookInfo (callers are its own controller and tests, plus the dashboard's reBook by URL — kept working by retaining orderId and the /rebook/difference route) and seat distributeSeat, whose Response<Ticket> shape is kept so ts-preserve-service, ts-preserve-other-service and rebook's dipatchSeat see only a different seat number, while ts-travel-service, ts-travel2-service and ts-travel-plan-service call left_tickets, which is untouched. Everything in ts-seat-service (group routes), ts-inside-payment-service, ts-order-service, ts-order-other-service, ts-consign-service, ts-food-service and ts-notification-service is an additive route under an existing gateway prefix, so their callers ts-cancel-service, ts-admin-order-service, ts-execute-service and ts-security-service are unaffected; ts-train-food-service, ts-route-service, ts-train-service, ts-user-service and ts-assurance-service are only called through existing routes or not at all, and ts-delivery-service keeps its rows (stated limit). ts-common is not edited (DTOs are per service), which dismisses its remaining importers: ts-admin-basic-info-service, ts-admin-route-service, ts-admin-travel-service, ts-admin-user-service, ts-auth-service, ts-basic-service, ts-config-service, ts-consign-price-service, ts-contacts-service, ts-food-delivery-service, ts-payment-service, ts-price-service, ts-route-plan-service, ts-station-food-service, ts-station-service, ts-verification-code-service and ts-wait-order-service.

## Guidance

**Queries:**

- search_docs: design document template required sections architecture conventions
- get_document: ENG@confluence::page.917505 (Guidelines - Engineering Design)
- shared_read: guidance/business.md, research/business.md, notes/business/group-rebook-grounding.md
- search_code (route): trainfoodservice, userservice, notifyservice, foodservice/consignservice/inside_pay_service routes
- search_code: findAssuranceByOrderId (ts-assurance-service@master)
- dispatch_research: upstream traces of rebook, seat, dashboard and gateway components
- blast_radius pages under shared/blast_radius/ (pre-fetched)

**Sources:**

- ENG@confluence::page.917505 — Guidelines - Engineering Design (active, mandatory)
- ARCH@confluence::page.753686 — Standards - Design Document Authoring (superseded, not followed)
- ARCH@confluence::page.1573683 — SVC - ts-rebook-service
- ARCH@confluence::page.1639832 — ADR-003 (gateway routes by prefix)
- design/notes/source-facts.md (source read in this run)

**Fallback:** not used

**Summary:** The Engineering standard requires: respect each service's existing layering and add no framework, database or dependency without a requirement; explicit request/response models validated at the boundary; routes and status conventions shaped like the service's existing ones (here the estate's Response{status,msg,data} envelope); every unhappy path mapped to a named behaviour; a diagram always paired with a text summary; every decision stated with its trade-off; bidirectional requirement traceability and nothing speculative. Its eleven-section layout is met through the rendered sections plus the Overview (architecture summary, decisions) and the design notes (request flow, data models, error table). The steering fallback was applied only for field budgets and the assumed/open-question convention, where the wiki is silent.
