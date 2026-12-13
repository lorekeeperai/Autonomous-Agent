"""The sketch before and after each scope round is kept in the run directory.

A scope round's event holds ids, surfaces and field names - nothing of the answer's text. Each
round (1, 2, 3 and the follow-up) writes the sketch its ask was put to and the sketch it was
answered with as two small JSON files (`nodes/scope_round_files.py`):
`<run directory>/scope_rounds/round-<n>-before.json` and `-after.json`; a contained role's run
directory is its agent directory, which the host reads (`read_round` finds either). The event
carries `sketches: {before, after}`. A file is bounded (`SKETCH_FILE_MAX_BYTES`), never read by a
role, and a write that fails costs nothing. Synthetic names only.
"""

from __future__ import annotations

import json
from contextlib import suppress
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import scope_round_files
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_followup import FOLLOWUP_PHASE
from autonomous_agent.nodes.scope_round_files import (
    FOLLOWUP_ROUND,
    ROUNDS_SUBDIR,
    SKETCH_FILE_MAX_BYTES,
    SKETCHES_KEY,
    keep,
    read_round,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    ScopeFollowup,
    author_in_segments,
)
from autonomous_agent.nodes.sketch_delta import answer_changes
from tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface import (
    HELD,
    INSIDE,
    REASONED,
    STASH,
)
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger


def _sketch(decisions: list[ScopeDecision], *more: Any) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [
                skeleton("S1").model_copy(update={"writes_under": ["ledger-service/src/"]}),
                *more,
            ],
            "scope_decisions": decisions,
        }
    )


ADDED = skeleton("S2", depends_on=("S1",)).model_copy(
    update={"writes_under": ["slot-service/src/"]}
)


async def _author(tmp_path: Path, *, fails_on: int | None = None) -> tuple[Any, StubAgent]:
    """The sketch, the one extra scope ask (round 3, which leaves `slot-service` open), then
    the follow-up, which adds a story."""
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent(
        [
            _sketch([INSIDE]),
            _sketch([REASONED]),
            ScopeFollowup(stories=[ADDED]),
            _story_details("S1"),
            _story_details("S2"),
        ],
        fails_on=fails_on,
    )
    agent.scripts_followup = True
    with suppress(Exception):  # a script cut short by `fails_on`: the records are read
        await author_in_segments(
            agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD
        )
    return led, agent


def _event(led: Any, phase: str) -> dict[str, Any]:
    [event] = [
        e for e in read_trace(led) if e.get("node") == ARCHITECT_NODE and e.get("phase") == phase
    ]
    return event


# --- the rounds -----------------------------------------------------------------------------------


async def test_a_scope_round_keeps_the_sketch_before_and_after_it(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path)
    event = _event(led, SCOPE_REASK_PHASE)
    assert event["round"] == 3
    assert event[SKETCHES_KEY] == {
        "before": "scope_rounds/round-3-before.json",
        "after": "scope_rounds/round-3-after.json",
    }
    run_dir = Path(str(led["run_dir"]))
    before = json.loads((run_dir / event[SKETCHES_KEY]["before"]).read_text(encoding="utf-8"))
    after = json.loads((run_dir / event[SKETCHES_KEY]["after"]).read_text(encoding="utf-8"))
    assert before == _sketch([INSIDE]).model_dump(mode="json")
    assert after == _sketch([REASONED]).model_dump(mode="json")
    # The round is replayed from the two files: what the event says the answer changed.
    replayed = answer_changes(
        DesignSketch.model_validate(before), DesignSketch.model_validate(after)
    )
    assert replayed == event["changed"] and replayed["decisions_changed"] == 1


async def test_the_follow_ups_additions_are_kept_too(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path)
    event = _event(led, FOLLOWUP_PHASE)
    assert event["added_stories"] == ["S2"]
    assert event[SKETCHES_KEY] == {
        "before": "scope_rounds/round-followup-before.json",
        "after": "scope_rounds/round-followup-after.json",
    }
    before, after = read_round(led["run_dir"], FOLLOWUP_ROUND)
    assert before is not None and after is not None
    assert [s["id"] for s in before["stories"]] == ["S1"]
    assert [s["id"] for s in after["stories"]] == ["S1", "S2"]
    assert after["stories"][1]["writes_under"] == ["slot-service/src/"]


async def test_a_round_whose_call_failed_keeps_the_sketch_it_was_put_to(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path, fails_on=2)
    event = _event(led, SCOPE_REASK_PHASE)
    assert event["taken"] is False
    assert event[SKETCHES_KEY] == {"before": "scope_rounds/round-3-before.json", "after": None}
    before, after = read_round(led["run_dir"], 3)
    assert before == _sketch([INSIDE]).model_dump(mode="json") and after is None


async def test_no_role_is_shown_the_files(tmp_path: Path) -> None:
    led, agent = await _author(tmp_path)
    assert (Path(str(led["run_dir"])) / ROUNDS_SUBDIR).is_dir()
    for call in agent.calls:
        assert ROUNDS_SUBDIR not in str(call.prompt)
        assert ROUNDS_SUBDIR not in json.dumps(call.history)


# --- the files ------------------------------------------------------------------------------------


def test_the_files_are_small_whole_and_relative_to_the_run_directory(tmp_path: Path) -> None:
    ledger = {"run_dir": str(tmp_path)}
    kept = keep(ledger, 1, _sketch([INSIDE]), _sketch([REASONED]))
    assert kept == {
        "before": "scope_rounds/round-1-before.json",
        "after": "scope_rounds/round-1-after.json",
    }
    names = sorted(p.name for p in (tmp_path / ROUNDS_SUBDIR).iterdir())
    assert names == ["round-1-after.json", "round-1-before.json"], "no temporary file is left"
    assert all(
        p.stat().st_size <= SKETCH_FILE_MAX_BYTES for p in (tmp_path / ROUNDS_SUBDIR).iterdir()
    )
    # A later sketch's round of the same number replaces the files: they are the last sketch's.
    keep(ledger, 1, _sketch([REASONED]), None)
    before, after = read_round(tmp_path, 1)
    assert before == _sketch([REASONED]).model_dump(mode="json") and after is None


def test_a_sketch_over_the_bound_keeps_its_stories_and_decisions(tmp_path: Path) -> None:
    assert SKETCH_FILE_MAX_BYTES == 262144
    wide = _sketch([INSIDE]).model_copy(update={"markdown": "## Overview\n\n" + "m" * 300_000})
    kept = keep({"run_dir": str(tmp_path)}, 2, wide, None)
    assert kept is not None and kept["before"] == "scope_rounds/round-2-before.json"
    before, _ = read_round(tmp_path, 2)
    assert before is not None
    assert before["stories"] == wide.model_dump(mode="json")["stories"]
    assert before["scope_decisions"] == wide.model_dump(mode="json")["scope_decisions"]
    assert "markdown" not in before
    assert before["truncated_here"].startswith(f"cut to {SKETCH_FILE_MAX_BYTES} bytes: ")
    assert "markdown" in before["truncated_here"]
    assert (tmp_path / ROUNDS_SUBDIR / "round-2-before.json").stat().st_size < 4096
    # Stories alone over the bound: nothing is written, and the record says so.
    many = wide.model_copy(
        update={
            "stories": [
                skeleton(f"S{n}").model_copy(update={"intent": "i" * 4000}) for n in range(1, 80)
            ]
        }
    )
    kept = keep({"run_dir": str(tmp_path)}, 3, many, None)
    assert kept == {
        "before": None,
        "after": None,
        "not_kept": f"before: over {SKETCH_FILE_MAX_BYTES} bytes",
    }
    assert read_round(tmp_path, 3) == (None, None)


def test_a_record_that_cannot_be_written_costs_nothing(tmp_path: Path) -> None:
    assert keep(None, 1, _sketch([INSIDE]), None) is None
    assert keep({}, 1, _sketch([INSIDE]), None) is None
    blocked = tmp_path / "file"
    blocked.write_text("x", encoding="utf-8")
    assert keep({"run_dir": str(blocked)}, 1, _sketch([INSIDE]), None) is None
    assert keep({"run_dir": str(tmp_path)}, 1, object(), None) is None
    assert read_round(tmp_path / "absent", 1) == (None, None)


def test_the_host_reads_a_contained_roles_files_from_its_agent_directory(tmp_path: Path) -> None:
    # A role in a container writes into its own run directory - the agent directory of the run.
    agent_dir = tmp_path / "agents" / "role-design-1"
    agent_dir.mkdir(parents=True)
    kept = keep({"run_dir": str(agent_dir)}, 1, _sketch([INSIDE]), _sketch([REASONED]))
    assert kept is not None and kept["before"] == "scope_rounds/round-1-before.json"
    assert not (tmp_path / ROUNDS_SUBDIR).exists()
    before, after = read_round(tmp_path, 1)  # the host: the run directory
    assert before == _sketch([INSIDE]).model_dump(mode="json")
    assert after == _sketch([REASONED]).model_dump(mode="json")
    assert scope_round_files.AGENTS_SUBDIR == "agents"
