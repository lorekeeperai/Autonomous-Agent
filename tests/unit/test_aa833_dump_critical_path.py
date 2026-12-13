"""The dump gives arm X's critical path and reads the `alone` rows of a re-ask.

The test preflight runs beside Business and the Architect, so its stage figure is not a slice of
the arm's wall: `x.profile.critical_path` holds the preflight's end against the first child's
start (the slack, `on_critical_path`), the preflight stage is marked `overlapped`, and
`x.trace.story_reask.alone` counts the length re-asks made with a story alone. A run recorded
without the stamps reads `{"not_applicable": <reason>}`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.unit.test_aa793_dump_cost_profile import T0, TRACE, _run, _write_jsonl


def _sessions(x_dir: Path, preflight_s: float, first_child_at: float) -> None:
    rows: list[dict[str, Any]] = []
    for name, kind, label, story, start, seconds in (
        ("demo-preflight-1", "preflight", "developer[test_preflight]", None, 0, preflight_s),
        ("demo-role-business-1", "role", "business", None, 0, 500.0),
        ("demo-role-architect_design-1", "role", "architect_design", None, 520, 800.0),
        ("demo-child-S-1-1", "child", "developer[S-1]", "S-1", first_child_at, 300.0),
        ("demo-child-S-2-1", "child", "developer[S-2]", "S-2", first_child_at + 50, 400.0),
        ("demo-role-integration-1", "role", "developer[integration]", None, 1810, 700.0),
    ):
        base = {"name": name, "kind": kind, "label": label, "story": story}
        rows.append({**base, "status": "launched", "at": T0 + start})
        rows.append({**base, "status": "exited", "at": T0 + start + seconds, "elapsed_s": seconds})
    _write_jsonl(x_dir / "launches.jsonl", rows)


def test_sessions_give_the_slack_and_the_preflight_is_marked_overlapped(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    _sessions(x_dir, preflight_s=80.0, first_child_at=1350)

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    assert profile["critical_path"] == {
        "preflight_end": flow_facts.iso(T0 + 80.0),
        "first_child_start": flow_facts.iso(T0 + 1350),
        "slack_s": 1270.0,
        "on_critical_path": False,
        "source": "containers",
    }
    preflight = profile["stages"]["test_preflight"]
    assert preflight["overlapped"] is True and preflight["on_critical_path"] is False
    assert preflight["wall_s"] == 80.0 and preflight["share"] == 0.025
    # No other stage is marked: they follow one another.
    for stage in ("business", "architect", "design_gate", "fan_out", "integration"):
        assert "overlapped" not in profile["stages"][stage], stage
    listed = [e for e in profile["top"]["wall"] if e["name"] == "test_preflight"]
    assert all(e["overlapped"] is True for e in listed)
    assert all("overlapped" not in e for e in profile["top"]["wall"] if e["name"] == "architect")


def test_a_preflight_that_outlasts_the_design_is_on_the_critical_path(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    _sessions(x_dir, preflight_s=1500.0, first_child_at=1350)

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    assert profile["critical_path"]["slack_s"] == -150.0
    assert profile["critical_path"]["on_critical_path"] is True
    assert profile["stages"]["test_preflight"]["on_critical_path"] is True


def test_roles_in_process_give_the_slack_from_the_artifacts_as_a_lower_bound(
    tmp_path: Path,
) -> None:
    run_dir, x_dir = _run(tmp_path)  # prompt.md at 0, design.json at 1500, preflight 90 s

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    path = profile["critical_path"]
    assert path["source"] == "artifacts" and path["slack_s"] == 1410.0
    assert path["preflight_end"] == flow_facts.iso(T0 + 90.0)
    assert path["first_child_start"] == flow_facts.iso(T0 + 1500)
    assert path["on_critical_path"] is False
    assert profile["stages"]["test_preflight"]["overlapped"] is True


def test_a_run_without_the_stamps_reads_not_applicable_with_its_reason(tmp_path: Path) -> None:
    trace = [e for e in TRACE if e.get("node") != "test_preflight"]
    run_dir, x_dir = _run(tmp_path, trace=trace)

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    assert set(profile["critical_path"]) == {"not_applicable"}
    assert "test_preflight" in profile["critical_path"]["not_applicable"]
    assert set(profile["stages"]["test_preflight"]) == {"not_applicable"}

    # A preflight that was timed, and no child that started: the stage is still overlapped, the
    # path reads its reason.
    other = tmp_path / "other"
    run_dir, x_dir = _run(other)
    (x_dir / "design.json").unlink()
    profile = flow_facts._x(run_dir, x_dir)["profile"]
    assert "design.json" in profile["critical_path"]["not_applicable"]
    preflight = profile["stages"]["test_preflight"]
    assert preflight["overlapped"] is True
    assert preflight["on_critical_path"] == profile["critical_path"]


def _reask(segment: int, alone: list[dict[str, Any]] | None) -> dict[str, Any]:
    event: dict[str, Any] = {
        "node": "segment",
        "phase": "story_reask",
        "role": "architect_design",
        "segment": segment,
        "stories": [
            {"story": row["story"], "field": "description", "taken": row["taken"], "alone": True}
            for row in alone or []
        ],
        "held": [],
    }
    if alone is not None:
        event["alone"] = alone
    return event


def test_the_alone_rows_of_a_reask_are_counted(tmp_path: Path) -> None:
    rows = [
        {"story": "S-1", "chars": 3000, "over": 600, "request_tokens": 21000, "output_tokens": 500,
         "elapsed_s": 12.5, "refused_again": False, "to": 2300, "taken": True},
        {"story": "S-2", "chars": 2900, "over": 500, "request_tokens": 20000, "output_tokens": 700,
         "elapsed_s": 20.25, "refused_again": True, "to": 2390, "taken": False},
    ]  # fmt: skip
    third = {"story": "S-7", "chars": 2500, "over": 100, "request_tokens": 19000,
             "output_tokens": 300, "elapsed_s": 7.25, "refused_again": False, "to": 2000,
             "taken": True, "why": "TimeoutError"}  # fmt: skip
    trace = [*TRACE, _reask(1, rows), _reask(2, []), _reask(3, [third])]
    run_dir, x_dir = _run(tmp_path, trace=trace)

    alone = flow_facts._x(run_dir, x_dir)["trace"]["story_reask"]["alone"]

    assert alone["count"] == 3
    assert alone["request_tokens"] == 60000 and alone["output_tokens"] == 1500
    assert alone["seconds"] == 40.0
    assert alone["taken"] == 2 and alone["refused_again"] == 1 and alone["failed"] == 1
    assert [r["story"] for r in alone["rows"]] == ["S-1", "S-2", "S-7"]
    assert alone["rows"][0] == {
        "role": "architect_design",
        "segment": 1,
        "story": "S-1",
        "request_tokens": 21000,
        "output_tokens": 500,
        "seconds": 12.5,
        "taken": True,
        "refused_again": False,
    }


def test_a_trace_whose_reask_events_carry_no_alone_list_says_so(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)  # one story_reask event, without the key
    block = flow_facts._x(run_dir, x_dir)["trace"]["story_reask"]
    assert block["events"] == 1
    assert (
        set(block["alone"]) == {"not_applicable"} and "AA-813" in block["alone"]["not_applicable"]
    )

    # The events carry the key and no re-ask was made alone: a count of zero, not a reason.
    other = tmp_path / "other"
    run_dir, x_dir = _run(other, trace=[*TRACE, _reask(2, [])])
    alone = flow_facts._x(run_dir, x_dir)["trace"]["story_reask"]["alone"]
    assert alone["count"] == 0 and alone["request_tokens"] == 0 and alone["rows"] == []


def test_the_new_keys_are_documented_where_the_dump_keys_are_listed() -> None:
    text = flow_facts.__doc__ or ""
    for key in ("critical_path", "on_critical_path", "overlapped", "slack_s"):
        assert key in text, key
    assert "story_reask.alone" in text
