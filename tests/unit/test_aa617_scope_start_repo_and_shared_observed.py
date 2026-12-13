"""An unprefixed write path belongs to the start repository on a multi-repository layout; an assumed
exclusion's `observed` skips a surface shared with an in-scope term.

Write paths: `surface_of("src/x")` is `src`, so on a members root (`<start>/` + `scratch/<repo>/`) a
write path whose first segment is neither `scratch`, the start repository nor a surface the terms or
the stories name is resolved against the start repository. A workspace that is one repository is
read by its directories.

Shared surfaces: a surface an in-scope term cites is the design's to change; the skip applies to the
findings and to `design_gate`/`assumed_exclusion`'s `observed`.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import Design
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.scope import (
    SCOPE_KEY,
    UNWRITTEN_PHASE,
    assumed_exclusion_event,
    design_scope_findings,
    multirepo_start_repository,
    sketch_scope_issues,
    story_writes,
    unwritten_event,
)
from tests.unit.test_consumers import _ledger
from tests.unit.test_scope_reads_writes import (
    GATEWAY,
    LEDGER,
    SLOT,
    _point,
    _story,
    _term,
    design,
    stash,
)

STASH = stash(_term("account", "in_scope", LEDGER), _term("seat", "in_scope", SLOT))


def _design() -> Design:
    return design(
        # The start repository's story spells its paths relative to the repository.
        _story("S1", writes=["src/x", "test/x"], calls=[_point("ledger-service", LEDGER)]),
        _story("S2", writes=["scratch/slot-service/src/"], calls=[_point("slot-service", SLOT)]),
    )


def test_an_unprefixed_write_is_the_start_repositorys() -> None:
    d = _design()
    assert unwritten_event(STASH, d, start_repo="ledger-service") is None
    assert design_scope_findings(STASH, d, start_repo="ledger-service") == []
    assert story_writes(d, start_repo="ledger-service") == {
        "ledger-service": {"S1"},
        "slot-service": {"S2"},
    }
    # A path that names a surface the terms or the stories know is that surface's, prefixed or not.
    named = design(_story("S1", writes=["slot-service/src/", "ledger-service/src/"]))
    assert sorted(story_writes(named, start_repo="ledger-service", known={"slot-service"})) == [
        "ledger-service",
        "slot-service",
    ]
    assert sketch_scope_issues(STASH, [["src/x"], ["scratch/slot-service/"]], []) != []
    assert (
        sketch_scope_issues(
            STASH, [["src/x"], ["scratch/slot-service/"]], [], start_repo="ledger-service"
        )
        == []
    )


def test_a_single_repository_workspace_is_read_as_before() -> None:
    d = _design()
    event = unwritten_event(STASH, d)
    assert event is not None and [s["surface"] for s in event["surfaces"]] == ["ledger-service"]
    assert story_writes(d) == {"src": {"S1"}, "test": {"S1"}, "slot-service": {"S2"}}


def test_the_layout_names_the_start_repository(tmp_path: Path) -> None:
    root = tmp_path / "trial"
    (root / "ledger-service" / ".git").mkdir(parents=True)
    (root / "scratch" / "slot-service" / ".git").mkdir(parents=True)
    assert multirepo_start_repository(str(root)) == "ledger-service"
    mono = tmp_path / "mono"
    (mono / ".git").mkdir(parents=True)
    (mono / "ledger-service").mkdir()
    assert multirepo_start_repository(str(mono)) is None
    assert multirepo_start_repository("") is None
    assert multirepo_start_repository(str(tmp_path / "missing")) is None


async def test_the_gate_reads_the_layout_from_the_workspace(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    root = tmp_path / "trial"
    (root / "ledger-service" / ".git").mkdir(parents=True)
    led["workspace"] = str(root)
    led[SCOPE_KEY] = STASH
    await build_design_gate(led).invoke_async(_design().model_dump_json(), led)
    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    assert [e for e in events if e.get("phase") == UNWRITTEN_PHASE] == []
    [scope] = [e for e in events if e.get("phase") == "scope"]
    assert scope["findings"] == [] and "ledger-service" in scope["surfaces"]
    assert "src" not in scope["surfaces"]


def test_observed_is_kept_on_a_surface_shared_with_an_in_scope_term() -> None:
    card = {**_term("card", "excluded", LEDGER), "basis": "assumption"}
    record = stash(_term("account", "in_scope", LEDGER), card)
    d = design(_story("S1", writes=["ledger-service/src/main/java/"]))
    [row] = assumed_exclusion_event(record, d)["decisions"]
    assert row["observed"] == "kept" and row["stories"] == []
    # A surface only the excluded term cites still reads `reversed` when a story reaches it.
    wide = {**_term("card", "excluded", LEDGER, GATEWAY), "basis": "assumption"}
    d2 = design(
        _story("S1", writes=["ledger-service/src/"]), _story("S2", writes=["gateway-service/src/"])
    )
    [row] = assumed_exclusion_event(stash(_term("account", "in_scope", LEDGER), wide), d2)[
        "decisions"
    ]
    assert row["observed"] == "reversed" and row["stories"] == ["S2"]
