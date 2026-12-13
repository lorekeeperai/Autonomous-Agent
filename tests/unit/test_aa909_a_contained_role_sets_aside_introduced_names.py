"""A contained design role sets aside the names its design introduces as the gate does.

The gate reads "introduced" from the workspace (an emitted identifier whose leaf name no existing
file of the story's surfaces spells). A design role in a container has no workspace, so the host
writes a names index of the workspace into the design role's input
(`grounding/names_index.py`): the words of every surface, bounded as the gate's scan is, so the
rule is answered without the tree and the two lookups read the same identifiers. Synthetic names
only.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from autonomous_agent import dispatcher
from autonomous_agent.agent_protocol import INPUT_DIR, AgentSpec
from autonomous_agent.grounding import names_index
from autonomous_agent.grounding.consumers import introduced_identifiers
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

MAIL = "mail-service@main::mail.Sender.send#1"
AUDIT = "audit-service@main::audit.Reader.read#1"
EMITS = (
    "ledger.events.SettleRequest",  # existing: a file of the surface spells it
    "ledger.events.ReturnNotice",  # introduced: no file spells the leaf
    "ledger.Notice",  # not introduced: `Notice` is part of an existing word
    "ledger.return-window-ms",  # introduced: a leaf with other characters, no word of it held
    "ledger.settle-window-ms",  # not introduced: the surface spells it
    "POST /api/ledger/returns",  # introduced route
)
INTRODUCED = ["ledger.events.ReturnNotice", "ledger.return-window-ms", "POST /api/ledger/returns"]


class Store:
    """A `search_code` caller: an introduced name finds a look-alike part, any other the mail
    part."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, term: str) -> str:
        self.calls.append(term)
        return AUDIT if ("Return" in term or "return" in term) else MAIL


def _mono(root: Path) -> Path:
    (root / ".git").mkdir(parents=True)
    source = root / "ledger-service" / "src"
    source.mkdir(parents=True)
    (source / "Settle.java").write_text(
        "class SettleRequest { SettleNoticeBoard board; }\n", encoding="utf-8"
    )
    (source / "application.properties").write_text("ledger.settle-window-ms=5\n", encoding="utf-8")
    for other in ("mail-service", "audit-service"):
        (root / other).mkdir()
        (root / other / "A.java").write_text("class ReturnNotice {}\n", encoding="utf-8")
    (root / "README.md").write_text("ReturnNotice\n", encoding="utf-8")
    return root


def _emitting(*writes: str) -> Any:
    story = _story("S1", writes=list(writes or ("ledger-service/src/",))).model_copy(
        update={"emits": list(EMITS)}
    )
    return design(story)


def _contained(tmp_path: Path, workspace: Path | None) -> dict[str, Any]:
    """A contained role's ledger: its agent directory, an empty workspace, and - with
    `workspace` - the input the host wrote for it."""
    agent_dir = tmp_path / "run" / "agents" / "role-architect_design-1"
    (agent_dir / "workspace").mkdir(parents=True)
    if workspace is not None:
        spec = AgentSpec(kind="role", role="architect_design", label="architect_design")
        names_index.write_for(agent_dir, spec, {"workspace": str(workspace)})
    return {"run_dir": str(agent_dir), "workspace": str(agent_dir / "workspace")}


def test_the_index_answers_the_rule_as_the_workspace_does(tmp_path: Path) -> None:
    root = _mono(tmp_path / "ws")
    assert introduced_identifiers(_emitting(), str(root)) == INTRODUCED
    tree = names_index.IndexedTree(names_index.build(str(root)))  # type: ignore[arg-type]
    assert introduced_identifiers(_emitting(), None, tree=tree) == INTRODUCED
    # A module the repository does not hold yet is read as empty; a path that is a file, or a
    # surface that holds no file, is unknown - on both sides.
    (root / "empty-service").mkdir()
    tree = names_index.IndexedTree(names_index.build(str(root)))  # type: ignore[arg-type]
    for writes in (["new-service/src/"], ["README.md"], ["empty-service/"], ["mail-service/"]):
        the_design = _emitting(*writes)
        assert introduced_identifiers(the_design, None, tree=tree) == introduced_identifiers(
            the_design, str(root)
        ), writes


def test_a_members_root_is_indexed_by_clone(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    for repo in ("ledger-service", "scratch/mail-service"):
        (root / repo / ".git").mkdir(parents=True)
        (root / repo / "src").mkdir()
    (root / "ledger-service" / "src" / "a.js").write_text("SettleRequest\n", encoding="utf-8")
    (root / "scratch" / "mail-service" / "src" / "b.js").write_text("Sender\n", encoding="utf-8")
    tree = names_index.IndexedTree(names_index.build(str(root)))  # type: ignore[arg-type]
    for writes in (["src/"], ["scratch/mail-service/src/"], ["scratch/audit-service/"], ["lib/"]):
        the_design = _emitting(*writes)
        assert introduced_identifiers(the_design, None, tree=tree) == introduced_identifiers(
            the_design, str(root)
        ), writes
    assert introduced_identifiers(_emitting("src/"), None, tree=tree)


def test_a_contained_role_searches_what_the_gate_searches(tmp_path: Path) -> None:
    root = _mono(tmp_path / "ws")
    the_design = _emitting()
    # Without the index every name is searched, a look-alike part is named.
    blind = Store()
    before = lookup(the_design, _contained(tmp_path / "a", None), blind, cap=24, design_cap=48)
    assert len(blind.calls) == len(EMITS) and before.names_index is False
    assert sorted(before.report.consumers) == ["audit-service", "mail-service"]
    # With it: the introduced names are set aside, as at the gate.
    contained = _contained(tmp_path / "b", root)
    store = Store()
    found = lookup(the_design, contained, store, cap=24, design_cap=48)
    assert found.names_index is True and found.workspace_read is False
    assert found.report.introduced == INTRODUCED
    assert len(store.calls) == len(EMITS) - len(INTRODUCED)
    assert sorted(found.report.consumers) == ["mail-service"]
    # The gate, with the workspace, replays the record, searches nothing and agrees.
    assert write_record(contained, the_design, found) is True
    host = {"run_dir": str(tmp_path / "b" / "run"), "workspace": str(root)}
    record = read_record(host)
    assert record is not None and record["names_index"] is True
    gate = lookup(the_design, host, store, cap=24, design_cap=48, record=record)
    assert gate.searched == 0 and gate.names_index is False
    said = role_lookup(record, the_design, gate)
    assert said["agrees"] is True and said["role_only"] == [] and said["gate_only"] == []
    assert said["role_names_index"] is True


def test_only_the_design_roles_input_holds_the_index(tmp_path: Path) -> None:
    root = _mono(tmp_path / "ws")
    led = {"workspace": str(root)}
    for spec in (
        AgentSpec(kind="researcher", role="architect_design", label="r", job=1),
        AgentSpec(kind="child", role="developer", label="c", story="S1"),
        AgentSpec(kind="role", role="business", label="business"),
    ):
        assert names_index.write_for(tmp_path / spec.kind / spec.role, spec, led) is None
        assert not (tmp_path / spec.kind / spec.role).exists()
    spec = AgentSpec(kind="role", role="architect_design", label="architect_design")
    facts = names_index.write_for(tmp_path / "role", spec, led)
    assert facts is not None and facts["written"] is True
    assert facts["surfaces"] == 3 and facts["bytes"] > 0
    assert (tmp_path / "role" / INPUT_DIR / names_index.NAMES_INDEX_FILE).is_file()
    # Both dispatchers hand it over where they write the input
    # (through `hand_over`, which records and reuses what `write_for` writes).
    assert "names_index.hand_over(" in inspect.getsource(dispatcher)
    hosted = Path(dispatcher.__file__).parents[1] / "extensions" / "agentcore" / "dispatcher.py"
    assert "names_index.hand_over(" in hosted.read_text(encoding="utf-8")
    assert "write_for(agent_dir, spec, ledger)" in inspect.getsource(names_index.hand_over)


def test_an_index_over_the_bound_or_of_no_workspace_is_not_written(
    tmp_path: Path, monkeypatch: Any
) -> None:
    root = _mono(tmp_path / "ws")
    spec = AgentSpec(kind="role", role="architect_design", label="architect_design")
    monkeypatch.setattr(names_index, "NAMES_INDEX_MAX_BYTES", 10)
    facts = names_index.write_for(tmp_path / "over", spec, {"workspace": str(root)})
    assert facts == {"written": False, "why": names_index.WHY_OVER_BOUND}
    facts = names_index.write_for(tmp_path / "none", spec, {"workspace": str(tmp_path / "no")})
    assert facts == {"written": False, "why": names_index.WHY_NO_WORKSPACE}
    # A role that finds no index searches every name; a file it cannot read is no index.
    contained = _contained(tmp_path / "c", None)
    assert names_index.read(contained) is None
    target = Path(contained["run_dir"]) / INPUT_DIR / names_index.NAMES_INDEX_FILE
    target.parent.mkdir(parents=True)
    target.write_bytes(b"not gzip")
    assert names_index.read(contained) is None
    assert lookup(_emitting(), contained, Store(), cap=24, design_cap=48).names_index is False


async def test_the_looks_event_says_the_index_was_read(tmp_path: Path) -> None:
    root = _mono(tmp_path / "ws")
    contained = _contained(tmp_path, root)
    await asked(StubAgent([ReachAnswer()]), _emitting(), contained, None, None, Store())
    event = next(e for e in read_trace(contained) if e.get("phase") == REACH_REASK_PHASE)
    assert event["names_index"] is True and event["workspace_read"] is False
    assert event["introduced"] == len(INTRODUCED)
    assert [i["part"] for i in event["issues"]] == ["mail-service"]
