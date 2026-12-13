"""One consumers lookup per design.

The design role looks the emitted identifiers up for its one look at the finished design, and the
design gate needs the same answers. Both call `grounding.consumers_lookup.lookup`, so a role in a
container - no workspace, no estate listing - searches the run's spaces as the gate does; the
role's answers travel as a record beside its trace (`consumers_lookup.json`) and the gate replays
them: a term the role searched under the same space scope is not searched again. Synthetic names
only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.grounding import consumers_lookup
from autonomous_agent.grounding.consumers import CONSUMERS_PHASE
from autonomous_agent.grounding.consumers_lookup import (
    LOOKUP_RECORD_FILE,
    lookup,
    read_record,
    write_record,
)
from autonomous_agent.grounding.run_spaces import RUN_SPACES_KEY
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import design_gate, reach_reask
from autonomous_agent.nodes.reach_reask import REACH_REASK_PHASE, ReachAnswer, asked
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger

MAIL = "mail-service@main::mail.Sender.send#1"
AUDIT = "audit-service@main::audit.Reader.read#1"
OWN = "ledger-service@main::ledger.Settle.run#1"
SPACES = ["ledger-service@main", "mail-service@main", "audit-service@main"]


class Store:
    """A `search_code` caller that takes space ids: every term is mentioned by two other parts."""

    accepts_space_ids = True

    def __init__(self, fails: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.fails = fails

    def __call__(self, term: str, space_ids: Any = ()) -> str:
        self.calls.append((term, tuple(space_ids)))
        if term in self.fails:
            return "error: the store timed out"
        return f"{OWN}\n{MAIL}\n{AUDIT}"


def _emitting(*emits: str) -> Any:
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(
        update={"emits": list(emits or ("ledger.settled", "ledger.reversed"))}
    )
    return design(story)


def _gate(led: Any, the_design: Any, caller: Any) -> dict[str, Any]:
    design_gate._consumers_lookup(led, the_design, caller, 24, [], None, design_cap=48)
    return [e for e in read_trace(led) if e.get("phase") == CONSUMERS_PHASE][-1]


def _reach(led: Any) -> dict[str, Any]:
    return next(e for e in read_trace(led) if e.get("phase") == REACH_REASK_PHASE)


async def test_the_gate_reads_the_roles_lookup_and_searches_nothing_again(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    store = Store()
    await asked(StubAgent([ReachAnswer()]), _emitting(), led, None, None, store)
    searched = len(store.calls)
    assert searched == 2 and _reach(led)["lookup_record"] is True
    event = _gate(led, _emitting(), store)
    assert len(store.calls) == searched, "the gate searched nothing the role had searched"
    assert event["role_lookup"] == {
        "found": True,
        "replayed": 2,
        "searched": 0,
        "agrees": True,
        "role_only": [],
        "gate_only": [],
    }
    assert sorted(event["consumers"]) == sorted(i["part"] for i in _reach(led)["issues"])
    assert event["looked_up"] == 2 and event["calls"] == 2, "the record's own counts are unchanged"


def test_without_a_record_the_gate_looks_up_as_before(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    store = Store()
    event = _gate(led, _emitting(), store)
    assert len(store.calls) == 2 and event["role_lookup"] == {"found": False}
    assert sorted(event["consumers"]) == ["audit-service", "mail-service"]


def test_both_sides_call_the_one_function_with_the_one_pair_of_caps() -> None:
    for module in (reach_reask, design_gate):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "consumers_lookup.lookup(" in source, module.__name__
        assert not hasattr(module, "consumers_by_name"), f"{module.__name__} holds its own copy"


def test_a_role_without_a_workspace_searches_the_runs_spaces_too(tmp_path: Path) -> None:
    """A contained role knows no corpus (no workspace, no estate
    listing); the run's resolved space ids are on its ledger, and its calls name them."""
    agent_dir = tmp_path / "agents" / "role-architect_design-1"
    (agent_dir / "workspace").mkdir(parents=True)
    contained = {
        "run_dir": str(agent_dir),
        "workspace": str(agent_dir / "workspace"),
        RUN_SPACES_KEY: {"space_ids": SPACES, "unmatched": []},
    }
    store = Store()
    found = lookup(_emitting(), contained, store, cap=24, design_cap=48)
    assert {ids for _, ids in store.calls} == {tuple(SPACES)}, "every call names the run's spaces"
    assert found.space_filtered is True and found.workspace_read is False
    assert sorted(found.report.consumers) == ["audit-service", "mail-service"]
    # A hit in a space outside the run is dropped there as it is at the gate.
    outside = Foreign()
    found = lookup(_emitting(), contained, outside, cap=24, design_cap=48)
    assert "elsewhere-service" not in found.report.consumers
    assert found.report.outside_corpus == 2


class Foreign(Store):
    """A store that also holds a space outside the run."""

    def __call__(self, term: str, space_ids: Any = ()) -> str:
        self.calls.append((term, tuple(space_ids)))
        return f"{MAIL}\nelsewhere-service@main::x.Y.z#1"


def test_a_contained_roles_record_is_found_under_its_agent_directory(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[RUN_SPACES_KEY] = {"space_ids": SPACES, "unmatched": []}
    agent_dir = Path(led["run_dir"]) / "agents" / "role-architect_design-1"
    (agent_dir / "workspace").mkdir(parents=True)
    contained = {
        "run_dir": str(agent_dir),
        "workspace": str(agent_dir / "workspace"),
        RUN_SPACES_KEY: led[RUN_SPACES_KEY],
    }
    store = Store()
    found = lookup(_emitting(), contained, store, cap=24, design_cap=48)
    assert write_record(contained, _emitting(), found) is True
    assert (agent_dir / LOOKUP_RECORD_FILE).is_file()
    record = read_record(led)
    assert record is not None and sorted(record["answers"]) == ["ledger.reversed", "ledger.settled"]
    assert record["workspace_read"] is False
    lookup(_emitting(), led, store, cap=24, design_cap=48, record=record)
    assert len(store.calls) == 2, "the host's lookup replays the contained role's answers"


def test_answers_of_another_space_scope_are_not_replayed(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    store = Store()
    unscoped = lookup(_emitting(), led, store, cap=24, design_cap=48)
    assert unscoped.space_filtered is False and write_record(led, _emitting(), unscoped)
    led[RUN_SPACES_KEY] = {"space_ids": SPACES, "unmatched": []}
    (Path(led["workspace"]) / ".git").mkdir(parents=True, exist_ok=True)
    (Path(led["workspace"]) / "ledger-service").mkdir()
    (Path(led["workspace"]) / "mail-service").mkdir()
    (Path(led["workspace"]) / "audit-service").mkdir()
    event = _gate(led, _emitting(), store)
    assert len(store.calls) == 4, "an unfiltered answer says nothing about a filtered call"
    assert event["role_lookup"]["replayed"] == 0
    assert event["role_lookup"]["why"] == "the role's lookup read another space scope"


def test_a_failed_answer_is_not_recorded_and_is_asked_again(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    failing = Store(fails=("ledger.reversed",))
    first = lookup(_emitting(), led, failing, cap=24, design_cap=48)
    assert write_record(led, _emitting(), first)
    assert sorted(read_record(led)["answers"]) == ["ledger.settled"]  # type: ignore[index]
    store = Store()
    event = _gate(led, _emitting(), store)
    assert [term for term, _ in store.calls] == ["ledger.reversed"]
    assert event["role_lookup"]["replayed"] == 1 and event["role_lookup"]["searched"] == 1


def test_a_design_that_changed_is_searched_only_for_what_is_new(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    store = Store()
    first = lookup(_emitting(), led, store, cap=24, design_cap=48)
    assert write_record(led, _emitting(), first)
    grown = _emitting("ledger.settled", "ledger.reversed", "ledger.closed")
    event = _gate(led, grown, store)
    assert [term for term, _ in store.calls][2:] == ["ledger.closed"]
    assert event["role_lookup"]["replayed"] == 2 and event["role_lookup"]["agrees"] is None
    assert event["role_lookup"]["why"] == "the design changed after the role's lookup"


def test_a_record_that_cannot_be_read_or_written_is_no_record(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    (Path(led["run_dir"]) / LOOKUP_RECORD_FILE).write_text("{not json", encoding="utf-8")
    assert read_record(led) is None
    (Path(led["run_dir"]) / LOOKUP_RECORD_FILE).write_text(
        json.dumps({"version": 0, "answers": {}}), encoding="utf-8"
    )
    assert read_record(led) is None and read_record({}) is None
    found = lookup(_emitting(), led, Store(), cap=24, design_cap=48)
    assert write_record({"run_dir": str(tmp_path / "missing" / "dir")}, _emitting(), found) is False
    assert consumers_lookup.RECORD_VERSION == 1
