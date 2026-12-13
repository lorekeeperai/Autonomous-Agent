"""Gate findings left standing are listed; a path two stories claim is ordered before fan-out.

`task_gate`'s `p0_tasks` and `overview_oversize`, `design_gate`'s `verbosity` and the fan-out's "one
path claimed by two stories" are never re-asked (the task gate runs after the children built; an
Overview's or a field's length is a quality signal) - each is one line of `status.md`'s
`## Findings left standing` (and of `flow_facts`' `x.findings`); and the stories whose declared write
sets claim one path are named as ordered pairs before any child starts, the later never starting
ahead of or beside the earlier.
"""

from __future__ import annotations

from pathlib import Path
from pathlib import PurePosixPath as P

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.nodes.design_backlog import HELD_WRITE_SET
from autonomous_agent.nodes.dev_pool import DevPool, claimed_path_pairs, note_claimed_paths
from autonomous_agent.nodes.render import OVERVIEW_SOFT_LIMIT_CHARS
from autonomous_agent.nodes.req_gate import note_overview_oversize, note_verbosity
from autonomous_agent.nodes.task_gate import note_plan_shape
from autonomous_agent.nodes.terminal import STANDING_HEADING, _standing_section
from autonomous_agent.shape import SHAPE
from autonomous_agent.standing import STANDING_KEY, note_standing, standing_findings
from tests.unit.test_consumers import _design, _story
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import Pool, fan_out_of, node_input, plan_for, writes
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task

CLAIMED = (
    "'svc/src/Shared.java' is claimed by 2 stories (S-1, S-2); the merged implementation lists it "
    "once, and nothing downstream reports a doubly-claimed path"
)


def _ledger(tmp_path: Path) -> tuple[RunLedger, Settings]:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    return new_run(settings, "r1"), settings


def test_a_finding_of_each_kind_is_in_the_status_section(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    assert _standing_section(led) == "", "nothing standing, no section"
    # `task_gate` `p0_tasks`: a P0 story with more tasks than its maximum.
    led[SHAPE] = {"p0_ids": ["S-1"]}
    over = settings.shape_thresholds.p0_max_tasks + 1
    plan = make_plan(*(make_task(f"T-{n}", stories=["S-1"]) for n in range(over)))
    note_plan_shape(led, plan, settings)
    # `task_gate` `overview_oversize`.
    note_overview_oversize(led, "task_gate", "x" * (OVERVIEW_SOFT_LIMIT_CHARS + 1))
    # `design_gate` `verbosity`: a description over its budget.
    note_verbosity(led, "design_gate", _design(_story("S-1", description="word " * 2_000)))
    # `developer` fan-out: one path claimed by two stories.
    note_claimed_paths(led, [CLAIMED, "S-2 was ready but the cap of 1 was reached"])
    kinds = [(f["node"], f["kind"]) for f in standing_findings(led)]
    assert kinds == [
        ("task_gate", "p0_tasks"),
        ("task_gate", "overview_oversize"),
        ("design_gate", "verbosity"),
        ("developer", "path_claimed_twice"),
    ]
    section = _standing_section(led)
    assert section.startswith(STANDING_HEADING) and STANDING_HEADING == "## Findings left standing"
    assert f"- task_gate `p0_tasks`: S-1 has {over} tasks" in section
    assert "- task_gate `overview_oversize`:" in section
    assert "- design_gate `verbosity`: 1 field over its budget" in section
    assert (
        "- developer `path_claimed_twice`: 'svc/src/Shared.java' is claimed by 2 stories" in section
    )
    assert "not re-asked" in section


def test_note_standing_dedupes_and_never_raises(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    note_standing(led, "task_gate", "p0_tasks", "S-1 has 8 tasks (max 6)")
    note_standing(led, "task_gate", "p0_tasks", "S-1 has 8 tasks (max 6)")
    assert len(led[STANDING_KEY]) == 1
    led[STANDING_KEY] = "not a list"
    note_standing(led, "task_gate", "p0_tasks", "x")
    assert standing_findings(led) == [{"node": "task_gate", "kind": "p0_tasks", "text": "x"}]
    note_standing(None, "task_gate", "p0_tasks", "x")
    assert standing_findings({}) == []  # type: ignore[arg-type]


def test_claimed_path_pairs_name_the_ordered_pairs() -> None:
    prefixes = {
        "S-1": [P("svc/src/a")],
        "S-2": [P("svc/src/a/deep"), P("svc/web")],
        "S-3": [P("lib")],
        "S-4": [],
        "S-5": [P("svc/web/x.js")],
    }
    assert claimed_path_pairs(["S-1", "S-2", "S-3", "S-4", "S-5"], prefixes) == [
        {"path": "svc/src/a", "first": "S-1", "then": "S-2"},
        {"path": "svc/web", "first": "S-2", "then": "S-5"},
    ]
    assert claimed_path_pairs(["S-3", "S-4"], prefixes) == []


@pytest.mark.unit
async def test_the_later_story_never_starts_ahead_of_the_earlier() -> None:
    """A runs; B (claims A's path and C's) is held; C is disjoint from A but claims B's path - the
    pair B, C is ordered before fan-out, so C does not start beside A, ahead of B."""
    stories = [
        writes(story_of("S-1"), "svc/a"),
        writes(story_of("S-2"), "svc/a/x", "svc/b"),
        writes(story_of("S-3"), "svc/b/y"),
    ]
    pool = Pool(plans={s.id: plan_for(s.id) for s in stories})
    result = await DevPool(pool, None).invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert pool.entered() == ["S-1", "S-2", "S-3"]
    assert not pool.together("S-2", "S-3") and not pool.together("S-1", "S-3")
    assert record["held_by"] == {"S-2": [HELD_WRITE_SET], "S-3": [HELD_WRITE_SET]}
    assert record["claimed_paths"] == [
        {"path": "svc/a", "first": "S-1", "then": "S-2"},
        {"path": "svc/b", "first": "S-2", "then": "S-3"},
    ]
    ordered = [f for f in record["findings"] if "ordered before fan-out" in f]
    assert len(ordered) == 2 and "S-3" in ordered[1] and "'svc/b'" in ordered[1]
    assert record["complete"] is True
