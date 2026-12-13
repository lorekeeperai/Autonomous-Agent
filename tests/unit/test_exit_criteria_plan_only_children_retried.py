"""End-to-end test of plan-only children retried and reported as not built.

One test, nine claims, each numbered
in a comment. Fixtures are the fan-out node tests' (`Pool`, `plan_for`, `_settings_retrying`), the design
backlog's, and the report tests' — reused, not copied — so a change in any of those files is met here.
The four documents are read from the checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.contracts import Unfinished
from autonomous_agent.ledger import read_trace, write_artifact
from autonomous_agent.nodes import dev_pool as dev_pool_module
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY, delivery_schedule
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_KEY,
    NOT_BUILT,
    STATUSES,
    design_backlog,
    ready,
    render_design_backlog,
    set_status,
    settled,
)
from autonomous_agent.nodes.dev_pool import DevPool
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    DESIGN_BACKLOG_HEADING,
    HALT_REASON_KEY,
    build_run_report,
)
from tests.unit.test_design_backlog_report import (
    _design,
    _design_gate,
    _now,
    _one_done_one_not_built,
    _report_ledger,
    _req_gate,
    _section,
)
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import (
    Pool,
    _attempt_events,
    _implemented,
    _ledger,
    _rows,
    _settings_retrying,
    fan_out_of,
    node_input,
    plan_for,
    writes,
)
from tests.unit.test_task_gate import _ledger as _gate_ledger
from tests.unit.test_task_gate import _write, implementation, plan, task

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = ("docs/architecture.md", "docs/gotchas.md", "README.md")


async def test_exit_criteria_plan_only_children_retried(tmp_path: Path) -> None:
    # (1) implementing, an empty first plan with a retry left → a second fresh child, one attempt event with
    # the plan-only why, `attempts` 2, usage summed over both.
    led1 = _ledger(tmp_path / "one")
    usage = {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110}
    pool1 = Pool(plan_sequence={"S1": [plan_for("S1"), _implemented("S1")]}, usage={"S1": usage})
    result1 = await DevPool(
        pool1, led1, settings=_settings_retrying(2, implement_code=True)
    ).invoke_async(node_input(design_of(story_of("S1"))))
    assert pool1.built == ["S1", "S1"]
    assert fan_out_of(result1)["attempts"] == {"S1": 2}
    events = _attempt_events(led1)
    assert [(e["story"], e["attempt"], e["of"], e["error"]) for e in events] == [
        ("S1", 1, 3, "plan-only: 0 of 1 tasks ticked and no file changed")
    ]
    assert result1.accumulated_usage["totalTokens"] == 220
    assert _rows(led1)["S1"]["status"] == "done"

    # (2) implementing, an empty plan with no retry left → accepted, row `not-built`, the comment the
    # Developer's own count, no halt.
    led2 = _ledger(tmp_path / "two")
    pool2 = Pool(plans={"S1": plan_for("S1")})
    result2 = await DevPool(
        pool2, led2, settings=_settings_retrying(0, implement_code=True)
    ).invoke_async(node_input(design_of(story_of("S1"))))
    assert pool2.built == ["S1"] and _attempt_events(led2) == []
    record2 = fan_out_of(result2)
    assert record2["produced"] == ["S1"] and record2["failed"] == [] and record2["stopped"] is False
    row2 = _rows(led2)["S1"]
    assert row2["status"] == NOT_BUILT and row2["comment"] == "0/1 tasks ticked · 0 files · built —"

    # (3) a plan-only run → no retry, row `done` (every plan is empty there by construction).
    led3 = _ledger(tmp_path / "three")
    pool3 = Pool(plans={"S1": plan_for("S1")})
    await DevPool(pool3, led3, settings=_settings_retrying(2, implement_code=False)).invoke_async(
        node_input(design_of(story_of("S1")))
    )
    assert pool3.built == ["S1"] and _rows(led3)["S1"]["status"] == "done"

    # (4) a plan that reports work — a tick with its implementation — is not retried and reads `done`;
    # the changed-file-no-tick branch of the predicate holds on a stand-in (the contract forbids the shape).
    from types import SimpleNamespace

    led4 = _ledger(tmp_path / "four")
    pool4 = Pool(plans={"S1": _implemented("S1")})
    await DevPool(pool4, led4, settings=_settings_retrying(2, implement_code=True)).invoke_async(
        node_input(design_of(story_of("S1")))
    )
    assert pool4.built == ["S1"] and _rows(led4)["S1"]["status"] == "done"
    assert not dev_pool_module.plan_is_empty(
        SimpleNamespace(
            tasks=[SimpleNamespace(done=False)],
            implementation=SimpleNamespace(files_added=[], files_modified=["a.py"], tests_added=[]),
        )
    )

    # (5) a dependant of a `not-built` story starts, and the finding names both stories.
    led5 = _ledger(tmp_path / "five")
    pool5 = Pool(plans={"S1": plan_for("S1"), "S2": _implemented("S2")})
    result5 = await DevPool(
        pool5, led5, settings=_settings_retrying(0, implement_code=True)
    ).invoke_async(
        node_input(
            design_of(
                writes(story_of("S1"), "src/s1"),
                writes(story_of("S2", depends_on=["S1"]), "src/s2"),
            )
        )
    )
    assert pool5.built == ["S1", "S2"]
    assert "S2 started on S1, which built nothing" in fan_out_of(result5)["findings"]

    # (6) `STATUSES` has five members in the stated order, the legend and the counts name `not-built`,
    # `settled` reads `done` and `not-built`, `set_status` refuses an unknown status.
    assert STATUSES == ("not-started", "started", "done", "not-built", "error")
    assert [settled(s) for s in STATUSES] == [False, False, True, True, False]
    design6 = _design("S1", "S2")
    backlog6 = design_backlog(design6, delivery_schedule(design6), now=_now)
    backlog6 = set_status(backlog6, "S1", NOT_BUILT, note="built nothing", now=_now)
    table6 = render_design_backlog(backlog6, run_id="r6")
    assert "`not-started → started → done | not-built | error`" in table6
    assert "not-built 1" in table6 and "| not-built |" in table6
    assert ready(backlog6) == ["S2"] or "S2" in ready(backlog6)
    with pytest.raises(ValueError, match="unknown design-backlog status"):
        set_status(backlog6, "S2", "built", note="x", now=_now)

    # (7) the single-Developer fill maps the account's `not built` to `not-built` and the event carries
    # `not_built`.
    led7, settings7 = _gate_ledger(
        tmp_path / "seven", implement_code=True, requirement_ids=["R-1"], story_ids=["S1", "S2"]
    )
    design7 = _design("S1", "S2")
    write_artifact(led7, "design.json", design7.model_dump_json(indent=2))
    schedule7 = delivery_schedule(design7)
    led7[DELIVERY_KEY] = schedule7.as_dict()
    led7[DESIGN_BACKLOG_KEY] = design_backlog(design7, schedule7, now=_now).as_dict()
    _write(Path(led7["workspace"]), "src/a.py", "tests/test_a.py")
    subject7 = plan(
        task("T-1", stories=["S1"], done=True),
        task("T-2", stories=["S2"]),
        implementation=implementation(files_added=["src/a.py"]),
        unfinished=[Unfinished(story_id="S2", reason="out of budget")],
    )
    result7 = await build_task_gate(led7, settings7).invoke_async(subject7.model_dump_json(), led7)
    assert HALT_REASON_KEY not in json.loads(payload_of(result7.results["task_gate"]))
    rows7 = {row["id"]: row for row in led7[DESIGN_BACKLOG_KEY]["rows"]}
    assert rows7["S2"]["status"] == NOT_BUILT and "out of budget" in rows7["S2"]["comment"]
    events7 = [
        e for e in read_trace(led7) if e["node"] == "task_gate" and e["phase"] == "design_backlog"
    ]
    assert len(events7) == 1 and events7[0]["not_built"] == 1

    # (8) `status.md`'s `## Design backlog` shows `not-built N` and a `**Not built:**` block.
    led8 = _report_ledger(tmp_path / "eight")
    _req_gate(led8, "R-1")
    _design_gate(led8, {"S1": ["R-1"], "S2": ["R-1"]})
    led8[DESIGN_BACKLOG_KEY] = _one_done_one_not_built().as_dict()
    await build_run_report(led8).invoke_async("{}", led8)
    section8 = _section(
        (Path(led8["run_dir"]) / "status.md").read_text(encoding="utf-8"), DESIGN_BACKLOG_HEADING
    )
    assert "not-built 1" in section8 and "**Not built:**" in section8 and "`S2`" in section8

    # (9) the documents name the status.
    for document in DOCUMENTS:
        text = (ROOT / document).read_text(encoding="utf-8")
        assert "not-built" in text, document
