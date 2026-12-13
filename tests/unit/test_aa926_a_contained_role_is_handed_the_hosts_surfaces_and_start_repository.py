"""A contained design role is handed the surfaces and the start repository the host derived.

The consumers lookup reads two things from the workspace besides the introduced names: the
**start repository** of a members root - a write path without a repository prefix is its -
and the **surfaces** a task of the run could touch (the corpus a hit is kept in). A design role
in a container has no workspace.

The host writes what it derived into the role's input - `input/workspace_layout.json`, a
small file of its own beside the names index (a workspace over the index bound still has it) -
and the role's lookup and its second look read it where the workspace cannot be read. A role
with the workspace reads the workspace; an image that does not know the file ignores it.

Synthetic names only.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent import agent_protocol
from autonomous_agent.agent_protocol import INPUT_DIR, AgentSpec
from autonomous_agent.grounding import handed_layout, names_index
from autonomous_agent.grounding.consumers_lookup import (
    lookup,
    read_record,
    role_lookup,
    write_record,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.reach_reask import REACH_REASK_PHASE, ReachAnswer, asked
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent

LEDGER_HIT = "ledger-service@main::ledger.Settle.run#1"
MAIL_HIT = "mail-service@main::mail.Sender.send#1"
ROLE = AgentSpec(kind="role", role="architect_design", label="architect_design")
NO_ESTATE = SimpleNamespace(estate_source=None, estate_names_file=None)


def _store(term: str) -> str:
    return f"{LEDGER_HIT}\n{MAIL_HIT}"


def _members_root(root: Path) -> Path:
    """A members root: the start repository beside `scratch/` with one clone; the root itself
    is no repository."""
    for repo in ("ledger-service", "scratch/mail-service"):
        (root / repo / ".git").mkdir(parents=True)
        (root / repo / "src").mkdir()
    (root / "ledger-service" / "src" / "a.js").write_text("SettleRequest\n", encoding="utf-8")
    (root / "scratch" / "mail-service" / "src" / "b.js").write_text("Sender\n", encoding="utf-8")
    return root


def _emitting() -> Any:
    # A path without a repository prefix: on a members root it is the start repository's.
    story = _story("S1", writes=["src/handlers/"]).model_copy(
        update={"emits": ["ledger.events.SettleRequest"]}
    )
    return design(story)


def _contained(base: Path, workspace: Path, *, layout: bool) -> dict[str, Any]:
    """A contained role's ledger: its agent directory, an empty workspace, the names index the
    host wrote - and, with `layout`, what the host derived of the workspace."""
    agent_dir = base / "run" / "agents" / "role-architect_design-1"
    (agent_dir / "workspace").mkdir(parents=True)
    host = {"workspace": str(workspace)}
    names_index.write_for(agent_dir, ROLE, host)
    if layout:
        facts = handed_layout.write_for(agent_dir, ROLE, NO_ESTATE, host)
        assert facts is not None and facts["written"] is True
    return {"run_dir": str(agent_dir), "workspace": str(agent_dir / "workspace")}


def test_on_a_members_root_the_two_lookups_agree_only_with_the_hosts_layout(
    tmp_path: Path,
) -> None:
    root = _members_root(tmp_path / "ws")
    the_design = _emitting()
    host = {"run_dir": str(tmp_path / "host"), "workspace": str(root)}
    gate = lookup(the_design, host, _store, cap=24, design_cap=48)
    assert gate.own == {"ledger-service"} and sorted(gate.report.consumers) == ["mail-service"]

    # Without the layout the role reads `src` as the surface it writes and names the start repository.
    blind = _contained(tmp_path / "a", root, layout=False)
    before = lookup(the_design, blind, _store, cap=24, design_cap=48)
    assert before.handed_layout is False and before.own == {"src"}
    assert sorted(before.report.consumers) == ["ledger-service", "mail-service"]
    assert write_record(blind, the_design, before) is True
    record = read_record({"run_dir": str(tmp_path / "a" / "run")})
    said = role_lookup(
        record,
        the_design,
        lookup(
            the_design,
            {"run_dir": str(tmp_path / "a" / "run"), "workspace": str(root)},
            _store,
            cap=24,
            design_cap=48,
            record=record,
        ),
    )
    assert said["agrees"] is False and said["role_only"] == ["ledger-service"]
    assert said["role_handed_layout"] is False

    # Handed the start repository, it reads the design as the gate does.
    handed = _contained(tmp_path / "b", root, layout=True)
    after = lookup(the_design, handed, _store, cap=24, design_cap=48)
    assert after.handed_layout is True and after.workspace_read is False
    assert after.own == gate.own
    assert sorted(after.report.consumers) == sorted(gate.report.consumers)
    assert write_record(handed, the_design, after) is True
    record = read_record({"run_dir": str(tmp_path / "b" / "run")})
    assert record is not None and record["handed_layout"] is True
    replayed = lookup(
        the_design,
        {"run_dir": str(tmp_path / "b" / "run"), "workspace": str(root)},
        _store,
        cap=24,
        design_cap=48,
        record=record,
    )
    said = role_lookup(record, the_design, replayed)
    assert said["agrees"] is True and said["role_only"] == [] and said["gate_only"] == []
    assert said["role_handed_layout"] is True and replayed.searched == 0


def test_the_layout_is_what_the_host_reads_of_the_workspace(tmp_path: Path) -> None:
    root = _members_root(tmp_path / "ws")
    assert handed_layout.derive(str(root), None, None) == {
        "version": handed_layout.LAYOUT_VERSION,
        "mono": False,
        "start_repo": "ledger-service",
        "surfaces": None,  # a members root without an estate listing: the host knows no corpus
    }
    # With the estate's names the surfaces are the host's corpus: the listing and the clones.
    listing = tmp_path / "estate.txt"
    listing.write_text("audit-service.git\nledger-service\n", encoding="utf-8")
    assert handed_layout.derive(str(root), None, str(listing))["surfaces"] == [  # type: ignore[index]
        "audit-service",
        "ledger-service",
        "mail-service",
    ]
    # One repository: no start repository; its directories are the surfaces.
    mono = tmp_path / "mono"
    (mono / ".git").mkdir(parents=True)
    (mono / "ledger-service").mkdir()
    (mono / "mail-service").mkdir()
    assert handed_layout.derive(str(mono), None, None) == {
        "version": handed_layout.LAYOUT_VERSION,
        "mono": True,
        "start_repo": None,
        "surfaces": ["ledger-service", "mail-service"],
    }
    assert handed_layout.derive(str(tmp_path / "nowhere"), None, None) is None


def test_the_role_keeps_its_hits_in_the_hosts_surfaces(tmp_path: Path) -> None:
    root = _members_root(tmp_path / "ws")
    listing = tmp_path / "estate.txt"
    listing.write_text("ledger-service\n", encoding="utf-8")  # the clone joins it on the host
    agent_dir = tmp_path / "run" / "agents" / "role-architect_design-1"
    (agent_dir / "workspace").mkdir(parents=True)
    settings = SimpleNamespace(estate_source=None, estate_names_file=str(listing))
    handed_layout.write_for(agent_dir, ROLE, settings, {"workspace": str(root)})
    contained = {"run_dir": str(agent_dir), "workspace": str(agent_dir / "workspace")}

    def store(term: str) -> str:
        return f"{MAIL_HIT}\nelsewhere-service@main::x.Y.z#1"

    found = lookup(_emitting(), contained, store, cap=24, design_cap=48)
    assert found.handed_layout is True
    assert sorted(found.report.consumers) == ["mail-service"]  # the hit outside the run is dropped
    host = {"run_dir": str(tmp_path / "host"), "workspace": str(root)}
    gate = lookup(_emitting(), host, store, cap=24, design_cap=48, estate_names_file=str(listing))
    assert sorted(gate.report.consumers) == sorted(found.report.consumers)


def test_only_the_design_roles_input_holds_the_layout_and_no_file_is_as_before(
    tmp_path: Path,
) -> None:
    root = _members_root(tmp_path / "ws")
    led = {"workspace": str(root)}
    for spec in (
        AgentSpec(kind="researcher", role="architect_design", label="r", job=1),
        AgentSpec(kind="child", role="developer", label="c", story="S1"),
        AgentSpec(kind="role", role="business", label="business"),
    ):
        target = tmp_path / spec.kind / spec.role
        assert handed_layout.write_for(target, spec, NO_ESTATE, led) is None
        assert not target.exists()
    facts = handed_layout.write_for(tmp_path / "role", ROLE, NO_ESTATE, led)
    assert facts == {"written": True, "start_repo": "ledger-service", "surfaces": None}
    path = tmp_path / "role" / INPUT_DIR / handed_layout.LAYOUT_FILE
    assert json.loads(path.read_text(encoding="utf-8"))["start_repo"] == "ledger-service"
    # A workspace the host cannot read hands nothing; a file this cannot read is no layout.
    nowhere = handed_layout.write_for(tmp_path / "none", ROLE, NO_ESTATE, {"workspace": "/no/x"})
    assert nowhere == {"written": False, "why": handed_layout.WHY_NO_WORKSPACE}
    contained = {"run_dir": str(tmp_path / "role"), "workspace": str(tmp_path / "empty")}
    path.write_text("not json", encoding="utf-8")
    assert handed_layout.read(contained) is None
    assert handed_layout.start_repository(contained) is None
    assert lookup(_emitting(), contained, _store, cap=24, design_cap=48).handed_layout is False
    # Both dispatchers write an agent's input through one function: the hand-over is there.
    assert "handed_layout.write_for(" in inspect.getsource(agent_protocol.write_agent_input)


def test_a_process_with_the_workspace_reads_the_workspace(tmp_path: Path) -> None:
    root = _members_root(tmp_path / "ws")
    agent_dir = tmp_path / "agent"
    other = _members_root(tmp_path / "other")
    (other / "ledger-service").rename(other / "billing-service")
    handed_layout.write_for(agent_dir, ROLE, NO_ESTATE, {"workspace": str(other)})
    here = {"run_dir": str(agent_dir), "workspace": str(root)}
    assert handed_layout.start_repository(here) == "ledger-service"
    found = lookup(_emitting(), here, _store, cap=24, design_cap=48)
    assert found.workspace_read is True and found.handed_layout is False
    assert found.own == {"ledger-service"}


async def test_the_second_look_says_it_read_the_layout_and_asks_what_the_gate_names(
    tmp_path: Path,
) -> None:
    root = _members_root(tmp_path / "ws")
    contained = _contained(tmp_path, root, layout=True)
    await asked(StubAgent([ReachAnswer()]), _emitting(), contained, None, None, _store)
    event = next(e for e in read_trace(contained) if e.get("phase") == REACH_REASK_PHASE)
    assert event["handed_layout"] is True and event["workspace_read"] is False
    assert [i["part"] for i in event["issues"]] == ["mail-service"]
