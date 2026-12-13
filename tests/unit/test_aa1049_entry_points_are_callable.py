"""Only what can be called is an entry point.

An integration point whose `api` is a type - a name with no call brackets and no path whose last
segment starts with a capital - is not an entry point: it raises no caller or guard finding.
Routes, callables and lower-case names such as a queue stay entry points.
"""

from __future__ import annotations

import pytest

from autonomous_agent.nodes.design_checks import (
    entry_point_findings,
    entry_points,
    is_type_name,
)
from tests.unit.test_aa1040_entry_point_asked_once import API, _point
from tests.unit.test_aa1045_answered_finding_reads_as_answered import _end_user


@pytest.mark.parametrize(
    "api",
    [
        "orders.entity.OrderRecord",
        "OrderRecordRepository",
        "orders.config.SecurityConfig",
        "`orders.entity.OrderStatus`",
    ],
)
def test_a_type_is_not_an_entry_point(api: str) -> None:
    assert is_type_name(api)
    story = _end_user(integration_points=[_point(api=api, caller="end user")])
    assert entry_points(story) == []
    assert entry_point_findings(story) == []


@pytest.mark.parametrize(
    "api",
    [
        API,
        "POST /api/v1/orders/settle",
        "onPay()",
        "OrderService.settle(String id)",
        "orders_notice",
        "settle",
        "",
    ],
)
def test_what_can_be_called_stays_an_entry_point(api: str) -> None:
    assert not is_type_name(api)


def test_a_story_with_types_and_one_callable_raises_one_finding() -> None:
    points = [
        _point(caller="end user"),
        _point(api="orders.entity.OrderRecord", caller="end user"),
        _point(api="orders.entity.OrderStatus", caller="end user"),
        _point(api="orders.config.SecurityConfig", caller="end user"),
    ]
    story = _end_user(integration_points=points)
    assert entry_points(story) == [API]
    assert len(entry_point_findings(story)) == 1
