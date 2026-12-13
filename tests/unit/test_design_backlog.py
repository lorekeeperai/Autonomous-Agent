"""`nodes/design_backlog.py` — the backlog shape, computed from a design and its delivery schedule.

The shape: a nine-column table, one task
file per row, statuses `not-started → started → done | error`, dated log lines, and a `ready` rule — every
dependency done, and while a P0 row is open only P0 rows.
"""

from __future__ import annotations

import pytest

import autonomous_agent.nodes.design_backlog as design_backlog_module
from autonomous_agent.contracts import Design, Impact, IntegrationPoint, UserStory
from autonomous_agent.nodes.delivery import delivery_schedule
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DESIGN_TASKS_DIR,
    STATUSES,
    DesignBacklog,
    design_backlog,
    ready,
    render_design_backlog,
    render_design_task,
    set_status,
    task_document,
)
from tests.unit.test_segments import story
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

NOW = "22/09/2026 12:00"


def _now() -> str:
    return NOW


def _story(
    ident: str, *, deps: tuple[str, ...] = (), priority: str = "P1", effort: str | None = "~30m"
) -> UserStory:
    return story(ident).model_copy(
        update={
            "depends_on": list(deps),
            "priority": priority,
            "effort": effort,
            "writes_under": [f"svc-{ident}/"],
        }
    )


def _design(*stories: UserStory) -> Design:
    return Design(
        markdown="## Overview\n\nOne service.\n",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _backlog(*stories: UserStory) -> DesignBacklog:
    design = _design(*stories)
    return design_backlog(design, delivery_schedule(design), now=_now)


# --- constants ----------------------------------------------------------------------------------


def test_the_names_are_the_ones_the_design_promises() -> None:
    assert DESIGN_BACKLOG_DOCUMENT == "DESIGN_BACKLOG.md"
    assert DESIGN_TASKS_DIR == "design_tasks"
    assert DESIGN_BACKLOG_KEY == "design_backlog"
    # `not-built` - a story whose final plan built nothing - sits
    # between the two states it lies between in meaning; the two terminals stay last.
    assert STATUSES == ("not-started", "started", "done", "not-built", "error")
    assert task_document("S-1") == "design_tasks/S-1.md"


# --- rows ---------------------------------------------------------------------------------------


def test_the_backlog_has_one_row_per_story_in_schedule_order() -> None:
    # S-3 depends on S-1; the schedule puts S-1 and S-2 first, then S-3.
    backlog = _backlog(_story("S-3", deps=("S-1",)), _story("S-1", priority="P0"), _story("S-2"))
    assert [row.id for row in backlog.rows] == backlog.order
    assert backlog.order.index("S-1") < backlog.order.index("S-3")
    assert backlog.order.index("S-2") < backlog.order.index("S-3")
    assert {row.id for row in backlog.rows} == {"S-1", "S-2", "S-3"}
    row = backlog.row("S-3")
    assert row.title == "story S-3"
    assert row.priority == "P1" and row.effort == "~30m"
    assert row.depends_on == ["S-1"]
    assert row.status == "not-started" and row.date == NOW and row.comment == "" and row.log == []
    assert row.date == NOW, "a new row carries its creation time, as a new /sdd row does"
    assert backlog.waves == [["S-1", "S-2"], ["S-3"]]


def test_a_story_the_schedule_could_not_place_is_still_a_row_with_a_finding() -> None:
    # S-2 depends on a story the design does not declare: the schedule appends it with a finding.
    backlog = _backlog(_story("S-1"), _story("S-2", deps=("S-9",)))
    assert [row.id for row in backlog.rows] == ["S-1", "S-2"]
    assert backlog.findings, "the schedule's finding is carried"


# --- ready --------------------------------------------------------------------------------------


def test_ready_offers_not_started_rows_whose_dependencies_are_done() -> None:
    backlog = _backlog(_story("S-1"), _story("S-2", deps=("S-1",)), _story("S-3"))
    assert ready(backlog) == ["S-1", "S-3"]
    started = set_status(backlog, "S-1", "started", note="attempt 1 of 3", now=_now)
    assert ready(started) == ["S-3"], "a started row is neither ready nor a satisfied dependency"
    done = set_status(started, "S-1", "done", note="plan", now=_now)
    assert ready(done) == [
        "S-3",
        "S-2",
    ], "backlog order: the schedule placed S-3 (no dependency) before S-2"
    assert ready(set_status(done, "S-3", "error", note="failed", now=_now)) == ["S-2"]


def test_ready_honours_the_p0_gate() -> None:
    backlog = _backlog(_story("S-1", priority="P0"), _story("S-2"), _story("S-3", priority="P0"))
    assert ready(backlog) == ["S-1", "S-3"], "while a P0 row is open only P0 rows are offered"
    one = set_status(backlog, "S-1", "done", note="plan", now=_now)
    assert ready(one) == ["S-3"]
    both = set_status(one, "S-3", "done", note="plan", now=_now)
    assert ready(both) == ["S-2"]


def test_a_dependency_on_an_undeclared_story_is_never_satisfied() -> None:
    backlog = _backlog(_story("S-1"), _story("S-2", deps=("S-9",)))
    assert ready(backlog) == ["S-1"]
    assert ready(set_status(backlog, "S-1", "done", note="plan", now=_now)) == []


# --- set_status ---------------------------------------------------------------------------------


def test_set_status_stamps_the_row_and_appends_a_log_line() -> None:
    backlog = _backlog(_story("S-1"))
    after = set_status(
        backlog, "S-1", "started", note="attempt 1 of 3", comment="child S-1", now=_now
    )
    row = after.row("S-1")
    assert (row.status, row.date, row.comment) == ("started", NOW, "child S-1")
    assert row.log == [f"- {NOW} — started — attempt 1 of 3"]
    assert backlog.row("S-1").status == "not-started", "the input is not mutated"
    again = set_status(after, "S-1", "done", note="3 tasks ticked", now=_now)
    assert again.row("S-1").log[-1] == f"- {NOW} — done — 3 tasks ticked"
    assert again.row("S-1").comment == "child S-1", "an omitted comment keeps the previous one"


def test_set_status_refuses_an_unknown_id_or_status() -> None:
    backlog = _backlog(_story("S-1"))
    with pytest.raises(ValueError, match="S-9"):
        set_status(backlog, "S-9", "done", note="x", now=_now)
    with pytest.raises(ValueError, match="finished"):
        set_status(backlog, "S-1", "finished", note="x", now=_now)


def test_set_status_uses_the_clock_when_no_now_is_given() -> None:
    after = set_status(_backlog(_story("S-1")), "S-1", "started", note="x")
    date = after.row("S-1").date
    assert (
        len(date) == 16
        and date[2] == "/"
        and date[5] == "/"
        and date[10] == " "
        and date[13] == ":"
    )


# --- rendering ----------------------------------------------------------------------------------


def test_render_design_backlog_is_the_sdd_table_with_struck_done_dependencies() -> None:
    backlog = _backlog(_story("S-1", priority="P0"), _story("S-2", deps=("S-1",), effort=None))
    text = render_design_backlog(backlog, run_id="r1")
    assert text.startswith("# Design backlog")
    assert "`r1`" in text
    header = (
        "| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |"
    )
    assert header in text
    assert (
        "|---:|------|-------------|:--------:|--------------|:------:|--------|------|---------|"
        in text
    )
    assert (
        f"| S-1 | [S-1](design_tasks/S-1.md) | story S-1 | P0 | — | ~30m | not-started | {NOW} | — |"
        in text
    )
    assert (
        f"| S-2 | [S-2](design_tasks/S-2.md) | story S-2 | P1 | S-1 | — | not-started | {NOW} | — |"
        in text
    )
    done = set_status(backlog, "S-1", "done", note="plan", comment="3 tasks", now=_now)
    text = render_design_backlog(done, run_id="r1")
    assert (
        f"| S-1 | [S-1](design_tasks/S-1.md) | story S-1 | P0 | — | ~30m | done | {NOW} | 3 tasks |"
        in text
    )
    assert "| ~~S-1~~ | — | not-started" in text, "a done dependency is struck through"


def test_a_pipe_in_a_title_cannot_split_the_row() -> None:
    weird = _story("S-1").model_copy(update={"title": "a | b"})
    text = render_design_backlog(_backlog(weird), run_id="r1")
    assert "a \\| b" in text


def test_render_design_task_follows_the_sdd_task_template() -> None:
    s1 = _story("S-1", priority="P0")
    s2 = _story("S-2", deps=("S-1",)).model_copy(
        update={
            "integration_points": [
                IntegrationPoint(
                    service="ts-auth-service",
                    api="POST /api/v1/auth",
                    direction="push",
                    evidence="ts-auth-service@master::route:POST:/api/v1/auth",
                )
            ],
            "test_plan": ["unit: login carries companyId", "contract: token has the claim"],
        }
    )
    backlog = _backlog(s1, s2)
    impact = Impact(
        component="ts-common@master::x.JWTUtil#1:abcd",
        service="ts-common",
        files=["JWTUtil.java"],
        effect="signature changes",
        repaired_by="S-2",
    )
    text = render_design_task(backlog, s2, [impact])
    assert text.startswith("# S-2: story S-2\n")
    assert "- Priority: P1 · Effort: ~30m" in text
    for heading in (
        "## Goal",
        "## Depends-On",
        "## Context",
        "## Steps",
        "## Files",
        "## Log",
    ):
        assert f"\n{heading}\n" in text, heading
    assert "## Tests" not in text and "## Acceptance" not in text
    assert "the test passes" in text and "Edit `A.java`." in text
    assert "- S-1" in text.split("## Depends-On")[1].split("## Context")[0]
    context = text.split("## Context")[1].split("## Steps")[0]
    assert "R1" in context and "ts-auth-service" in context and "POST /api/v1/auth" in context
    assert "ts-common@master::x.JWTUtil#1:abcd" in context and "signature changes" in context
    steps = text.split("## Steps")[1].split("## Files")[0]
    assert (
        "1. unit: login carries companyId" in steps and "2. contract: token has the claim" in steps
    )
    assert "- `svc-S-2/`" in text.split("## Files")[1].split("## Log")[0]
    assert text.split("## Goal\n")[1].splitlines()[0] == "the test passes"
    # a story with nothing declared says so rather than rendering an empty list
    alone = render_design_task(backlog, s1.model_copy(update={"writes_under": []}), [])
    assert "None." in alone.split("## Depends-On")[1].split("## Context")[0]
    assert "(not declared)" in alone.split("## Files")[1].split("## Log")[0]
    # the log lines are the row's
    logged = set_status(backlog, "S-2", "started", note="attempt 1 of 3", now=_now)
    assert (
        f"- {NOW} — started — attempt 1 of 3"
        in render_design_task(logged, s2, []).split("## Log")[1]
    )


# --- the ledger round trip ----------------------------------------------------------------------


def test_the_backlog_round_trips_through_the_ledger_dict() -> None:
    backlog = set_status(
        _backlog(_story("S-1", priority="P0"), _story("S-2", deps=("S-1",))),
        "S-1",
        "started",
        note="attempt 1 of 3",
        now=_now,
    )
    data = backlog.as_dict()
    assert isinstance(data, dict) and data["rows"][0]["status"] == "started"
    assert DesignBacklog.from_dict(data) == backlog
    assert DesignBacklog.from_dict(None).rows == [] and DesignBacklog.from_dict({}).rows == []


# --- the fifth status, `not-built` -------------------------------------------------------------------
#
# A story whose final accepted plan ticked nothing and changed no file is `not-built`, not `done`; it is
# settled for readiness (a dependant starts) and struck through as a dependency, counted and named in the
# legend, and `set_status` still refuses anything outside the five.


def test_not_built_is_a_status_that_renders_counts_and_reads_settled() -> None:
    backlog = _backlog(_story("S-1"), _story("S-2", deps=("S-1",)))
    after = set_status(
        backlog,
        "S-1",
        "not-built",
        note="the child returned a plan and built nothing",
        comment="0/15 tasks ticked · 0 files",
        now=_now,
    )
    row = after.row("S-1")
    assert row.status == "not-built"
    assert row.log[-1] == f"- {NOW} — not-built — the child returned a plan and built nothing"
    text = render_design_backlog(after, run_id="r1")
    assert (
        f"| S-1 | [S-1](design_tasks/S-1.md) | story S-1 | P1 | — | ~30m | not-built | {NOW} | "
        "0/15 tasks ticked · 0 files |"
    ) in text
    assert "not-started 1 · started 0 · done 0 · not-built 1 · error 0" in text
    assert "`not-started → started → done | not-built | error`" in text
    assert (
        "| ~~S-1~~ | ~30m | not-started" in text
    ), "a not-built dependency no longer holds its dependant"
    settled = design_backlog_module.settled
    assert [settled(status) for status in STATUSES] == [False, False, True, True, False]
    assert design_backlog_module.NOT_BUILT == "not-built"


def test_a_dependant_of_a_not_built_story_is_ready_and_the_p0_gate_closes() -> None:
    backlog = _backlog(_story("S-1", priority="P0"), _story("S-2", deps=("S-1",)), _story("S-3"))
    assert ready(backlog) == ["S-1"], "the open P0 hides S-3 and S-2 waits on S-1"
    not_built = set_status(backlog, "S-1", "not-built", note="built nothing", now=_now)
    assert ready(not_built) == [
        "S-3",
        "S-2",
    ], "settled: the gate closes and the dependant is offered"


def test_set_status_still_refuses_an_unknown_status() -> None:
    backlog = _backlog(_story("S-1"))
    with pytest.raises(ValueError, match="unknown design-backlog status 'built'"):
        set_status(backlog, "S-1", "built", note="x", now=_now)
