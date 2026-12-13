"""`convention_unplanned` reads what the child produced, the task titles second.

Authored tasks carry no steps, so the task gate reads the files the plan's `implementation` names
out of the workspace, attributes them to a story by its `writes_under`, and reports
`convention_unplanned` / `convention_unused` only when neither the produced files nor the task texts
name the value or the name.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import Design, SharedConvention, TaskPlan
from autonomous_agent.conventions import (
    CONVENTION_UNPLANNED,
    CONVENTION_UNUSED,
    CONVENTIONS,
    plan_conventions,
    produced_by_story,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.task_gate import note_plan_conventions
from tests.unit.test_consumers import _design, _story
from tests.unit.test_conventions_gates import _ledger
from tests.unit.test_task_gate import implementation
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task

QUEUE = SharedConvention(
    name="queueNames",
    kind="other",
    value="orders.settled.v1",
    owner="S-1",
    shared_with=["S-3"],
)


def _fixture() -> tuple[Design, TaskPlan]:
    design = _design(
        _story("S-1", writes_under=["alpha-service/src/"], shared_conventions=[QUEUE]),
        _story("S-3", writes_under=["beta-reports/"]),
    )
    plan = make_plan(
        make_task("T-1", stories=["S-1"], steps=[], done=True),
        make_task("T-2", stories=["S-3"], steps=[], done=True),
        implementation=implementation(
            files_added=["alpha-service/src/queues.py"],
            files_modified=["beta-reports/listener.py", "gone/missing.py"],
        ),
    )
    return design, plan


def test_titles_omit_the_value_and_the_patch_adds_it() -> None:
    design, plan = _fixture()
    # Without what was produced: the titles ("do T-1") name nothing.
    before = plan_conventions(design, plan)
    assert [f.kind for f in before["S-1"]] == [CONVENTION_UNPLANNED]
    assert [f.kind for f in before["S-3"]] == [CONVENTION_UNUSED]
    files = {
        "alpha-service/src/queues.py": 'SETTLED = "orders.settled.v1"\n',
        "beta-reports/listener.py": "subscribe(queueNames.SETTLED)\n",
    }
    produced = produced_by_story(design, plan, files.get)
    assert produced == {
        "S-1": ['SETTLED = "orders.settled.v1"\n'],
        "S-3": ["subscribe(queueNames.SETTLED)\n"],
    }, "a file is its story's by `writes_under`; an unreadable one is skipped"
    after = plan_conventions(design, plan, produced)
    assert after == {"S-1": [], "S-3": []}
    # A patch that lacks it still reports - the check measures the build.
    bare = plan_conventions(design, plan, {"S-1": ["x = 1\n"], "S-3": []})
    assert [f.kind for f in bare["S-1"]] == [CONVENTION_UNPLANNED]
    assert "produced file" in bare["S-1"][0].detail


def test_the_title_stays_a_secondary_signal() -> None:
    design, _ = _fixture()
    plan = make_plan(make_task("T-1", stories=["S-1"], steps=["declare queueNames"]))
    assert plan_conventions(design, plan, {"S-1": []})["S-1"] == []


def test_the_task_gate_reads_the_landed_files(tmp_path: Path) -> None:
    led, _settings = _ledger(tmp_path, "R-1")
    design, plan = _fixture()
    workspace = tmp_path / "ws"
    (workspace / "alpha-service" / "src").mkdir(parents=True)
    (workspace / "alpha-service" / "src" / "queues.py").write_text(
        'SETTLED = "orders.settled.v1"\n', encoding="utf-8"
    )
    led["workspace"] = str(workspace)
    note_plan_conventions(led, plan, design)
    event = next(
        e for e in read_trace(led) if e["node"] == "task_gate" and e.get("phase") == CONVENTIONS
    )
    assert event["stories"]["S-1"] == {"unplanned": [], "unused": []}
    assert event["stories"]["S-3"] == {"unplanned": [], "unused": ["queueNames"]}
    assert event["produced_files"] == 1
