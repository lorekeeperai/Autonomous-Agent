"""Dependencies are inputs, not landing order.

`nodes/delivery.dependency_backing` classifies every declared `depends_on` edge A→B as backed — shared
`writes_under` paths, a path B writes named in A's text, or an identifier B introduces (a stem of a file it
writes, a declaration in its description) named in A's text — or unbacked, with the waves the schedule
would lose without the edge. `design_gate` records it (event, ledger key, backlog header bullet,
`status.md`'s Delivery line); the schedule itself is unchanged. The Architect's prompt says what an edge is
for and what it costs. Fixtures: the two recorded contacts-limit designs (T0149, T0019), trimmed to the
fields the classifier reads, and six hand-written designs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import terminal
from autonomous_agent.nodes.delivery import (
    BACKED_BY_FILES,
    BACKED_BY_PATH,
    BACKED_BY_SYMBOL,
    DEPENDENCIES_KEY,
    DependencyBacking,
    delivery_schedule,
    dependencies_line,
    dependency_backing,
    introduced_identifiers,
)
from autonomous_agent.nodes.design_backlog import DESIGN_BACKLOG_DOCUMENT
from autonomous_agent.nodes.design_gate import build_design_gate
from tests.unit.test_design_gate import design, story
from tests.unit.test_design_gate_backlog import _ledger

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
PROMPT = ROOT / "autonomous_agent" / "grounding" / "prompts" / "architect_design.md"


def _fixture(name: str) -> SimpleNamespace:
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return SimpleNamespace(stories=[SimpleNamespace(**s) for s in data["stories"]])


def _s(
    sid: str,
    *,
    depends_on: list[str] | None = None,
    writes: list[str] | None = None,
    description: str = "d",
    test_plan: list[str] | None = None,
    measurable_done: str = "m",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=sid,
        title=sid,
        depends_on=depends_on or [],
        writes_under=writes or [],
        description=description,
        test_plan=test_plan or ["t"],
        measurable_done=measurable_done,
    )


def _design(*stories: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(stories=list(stories))


def _edges(backing: DependencyBacking) -> dict[tuple[str, str], str]:
    return {(e.from_id, e.to_id): e.backing for e in backing.backed}


def _unbacked(backing: DependencyBacking) -> dict[tuple[str, str], int]:
    return {(e.from_id, e.to_id): e.waves_cost for e in backing.unbacked}


# --- the recorded designs ------------------------------------------------------------------------


def test_the_t0149_chain_has_one_unbacked_edge_costing_one_wave() -> None:
    """S-2→S-1: disjoint files, S-2 never names InitData or its files → unbacked, and dropping it
    turns three waves into two. S-3→S-2: S-3 names `ContactsServiceImpl` and `ContactsServiceImplTest`,
    the files S-2 writes → backed by symbol (S-3 never names `MAX_CONTACTS_PER_ACCOUNT`)."""
    subject = _fixture("design_t0149_contacts_limit.json")
    backing = dependency_backing(subject)
    assert backing.declared == 2
    assert _unbacked(backing) == {("S-2", "S-1"): 1}
    assert _edges(backing) == {("S-3", "S-2"): BACKED_BY_SYMBOL}
    assert backing.widest_without_unbacked == 2
    assert backing.skipped == []
    assert dependencies_line(backing) == "2 declared · 1 unbacked (S-2→S-1)"
    # The schedule is the instrument's input, never its output: three waves, as recorded.
    assert delivery_schedule(subject).waves == [["S-1"], ["S-2"], ["S-3"]]


def test_the_t0019_edges_are_both_backed() -> None:
    """Two declared edges, both on S-1: the three stories share `ContactsServiceImplTest.java` (files),
    and S-3 also names `CONTACTS_LIST_FULL_MSG`, the constant S-1 introduces."""
    backing = dependency_backing(_fixture("design_t0019_contacts_limit.json"))
    assert backing.declared == 2 and backing.unbacked == []
    assert _edges(backing) == {("S-2", "S-1"): BACKED_BY_FILES, ("S-3", "S-1"): BACKED_BY_FILES}
    assert "CONTACTS_LIST_FULL_MSG" in introduced_identifiers(
        _fixture("design_t0019_contacts_limit.json").stories[0]
    )
    assert dependencies_line(backing) == "2 declared · 0 unbacked"


# --- hand-written designs ------------------------------------------------------------------------


def test_a_chain_with_one_unbacked_edge() -> None:
    """(i) S-2→S-1 by files, S-3→S-2 by a named path, S-4→S-3 unbacked costing one wave; without
    the unbacked edge the widest wave holds two stories."""
    subject = _design(
        _s("S-1", writes=["svc/alpha.py"], description="Add the alpha module."),
        _s("S-2", depends_on=["S-1"], writes=["svc/alpha.py", "svc/beta.py"]),
        _s("S-3", depends_on=["S-2"], writes=["svc/gamma.py"], description="Reads `svc/beta.py`."),
        _s("S-4", depends_on=["S-3"], writes=["svc/delta.py"], description="Add a delta helper."),
    )
    backing = dependency_backing(subject)
    assert _edges(backing) == {("S-2", "S-1"): BACKED_BY_FILES, ("S-3", "S-2"): BACKED_BY_PATH}
    assert _unbacked(backing) == {("S-4", "S-3"): 1}
    assert backing.widest_without_unbacked == 2
    assert backing.declared == 3


def test_a_python_pair_is_backed_by_the_function_the_prerequisite_defines() -> None:
    """(ii) `def compute_rebate` in S-1's description; S-2's test plan calls it."""
    subject = _design(
        _s(
            "S-1",
            writes=["app/rebate.py"],
            description="Add `def compute_rebate(order):` to app/rebate.py.",
        ),
        _s(
            "S-2",
            depends_on=["S-1"],
            writes=["tests/test_rebate_rules.py"],
            test_plan=["compute_rebate() returns 0 for an empty order"],
        ),
    )
    backing = dependency_backing(subject)
    assert _edges(backing) == {("S-2", "S-1"): BACKED_BY_SYMBOL} and backing.unbacked == []
    assert introduced_identifiers(subject.stories[0]) >= {"compute_rebate", "rebate"}


def test_a_javascript_pair_is_backed_by_the_export() -> None:
    """(iii) `export function parseTicket` in S-1; S-2 imports it."""
    subject = _design(
        _s(
            "S-1",
            writes=["src/ticket.js"],
            description="export function parseTicket(raw) in src/ticket.js",
        ),
        _s(
            "S-2",
            depends_on=["S-1"],
            writes=["src/booking.js"],
            description="import { parseTicket } from './ticket' and call it in bookSeat.",
        ),
    )
    backing = dependency_backing(subject)
    assert _edges(backing) == {("S-2", "S-1"): BACKED_BY_SYMBOL} and backing.unbacked == []


def test_a_design_without_edges_declares_zero() -> None:
    """(iv) nothing to classify: edges 0, the line reads `0 declared`, no finding."""
    backing = dependency_backing(_design(_s("S-1", writes=["a.py"]), _s("S-2", writes=["b.py"])))
    assert backing.declared == 0 and backing.backed == [] and backing.unbacked == []
    assert backing.skipped == []
    assert dependencies_line(backing) == "0 declared"
    assert backing.as_dict()["edges"] == 0


def test_a_diamond_with_every_edge_backed_keeps_its_waves() -> None:
    """(v) S-2 and S-3 on S-1 (files; a named path), S-4 on both (files; a constant S-3 defines)."""
    subject = _design(
        _s("S-1", writes=["core/model.py"], description="Add the model."),
        _s("S-2", depends_on=["S-1"], writes=["api/a.py", "core/model.py"]),
        _s(
            "S-3",
            depends_on=["S-1"],
            writes=["core/version.py"],
            description="Reads core/model.py; add `MODEL_VERSION = 2`.",
        ),
        _s(
            "S-4",
            depends_on=["S-2", "S-3"],
            writes=["api/a.py"],
            description="Serves MODEL_VERSION on /version.",
        ),
    )
    backing = dependency_backing(subject)
    assert backing.unbacked == [] and backing.declared == 4
    assert _edges(backing) == {
        ("S-2", "S-1"): BACKED_BY_FILES,
        ("S-3", "S-1"): BACKED_BY_PATH,
        ("S-4", "S-2"): BACKED_BY_FILES,
        ("S-4", "S-3"): BACKED_BY_SYMBOL,
    }
    assert backing.widest_without_unbacked == 2
    assert delivery_schedule(subject).waves == [["S-1"], ["S-2", "S-3"], ["S-4"]]


def test_a_cycle_and_an_unknown_id_keep_their_findings_and_skip_the_unplaceable_edge() -> None:
    """(vi) the schedule's findings are untouched; the edge to an undeclared story is skipped, the
    cycle's two edges are classified, and nothing raises."""
    subject = _design(
        _s("S-1", depends_on=["S-2"], writes=["a.py"]),
        _s("S-2", depends_on=["S-1"], writes=["b.py"]),
        _s("S-3", depends_on=["S-9"], writes=["c.py"]),
    )
    schedule = delivery_schedule(subject)
    assert any("cycle" in f for f in schedule.findings)
    assert any("S-9" in f for f in schedule.findings)
    backing = dependency_backing(subject, schedule)
    assert backing.skipped == ["S-3→S-9"]
    assert backing.declared == 2
    assert set(_unbacked(backing)) == {("S-1", "S-2"), ("S-2", "S-1")}
    assert all(cost >= 0 for cost in _unbacked(backing).values())


@pytest.mark.parametrize(
    "subject",
    [
        None,
        SimpleNamespace(stories="not a list"),
        SimpleNamespace(stories=[None, 3, SimpleNamespace(id=None)]),
        SimpleNamespace(
            stories=[
                SimpleNamespace(
                    id="S-1", depends_on=[None, 3, "S-1"], writes_under="str", description=None
                ),
                SimpleNamespace(
                    id="S-2",
                    depends_on=["S-1"],
                    writes_under=[1, None],
                    test_plan="x",
                    measurable_done=7,
                ),
            ]
        ),
    ],
)
def test_the_classifier_never_raises(subject: Any) -> None:
    backing = dependency_backing(subject)
    assert isinstance(backing, DependencyBacking)
    assert isinstance(dependencies_line(backing), str)
    assert DependencyBacking.from_dict(backing.as_dict()) == backing
    assert DependencyBacking.from_dict("garbage") == DependencyBacking()


# --- the gate, the backlog header, the status line -----------------------------------------------


def _gate_subject():
    s1 = story("S-1").model_copy(
        update={"writes_under": ["svc/a.py"], "description": "Add `def alpha():` to svc/a.py."}
    )
    s2 = story("S-2", ["S-1"]).model_copy(
        update={"writes_under": ["svc/b.py"], "description": "Add beta to svc/b.py."}
    )
    s3 = story("S-3", ["S-1"]).model_copy(
        update={"writes_under": ["svc/c.py"], "description": "gamma calls alpha() and returns it."}
    )
    return design(s1, s2, s3)


async def test_the_design_gate_records_the_backing(tmp_path: Path) -> None:
    """After the `delivery` event: one `dependencies` event with the counts and the unbacked edges,
    the record under `ledger["dependencies"]`, and the backlog header's bullet."""
    led = _ledger(tmp_path)
    await build_design_gate(led).invoke_async(_gate_subject().model_dump_json(), led)

    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    phases = [e.get("phase") for e in events]
    assert "dependencies" in phases and phases.index("delivery") < phases.index("dependencies")
    event = next(e for e in events if e.get("phase") == "dependencies")
    assert event["edges"] == 2 and event["backed"] == 1
    # S-3 pins the second wave whether or not S-2 waits in it, so this unbacked edge loses no wave
    # (`waves_cost` 0) — the count is of waves, not of a story's start — and the width without it is 2.
    assert event["unbacked"] == [{"from": "S-2", "to": "S-1", "waves_cost": 0}]
    assert event["widest_without_unbacked"] == 2
    assert event["skipped"] == 0

    record = led[DEPENDENCIES_KEY]
    assert record["edges"] == 2 and record["unbacked"] == event["unbacked"]
    assert DependencyBacking.from_dict(record).backed[0].backing == BACKED_BY_SYMBOL

    backlog = (Path(led["run_dir"]) / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    lines = backlog.splitlines()
    waves = next(i for i, ln in enumerate(lines) if ln.startswith("- Design:") and "Waves:" in ln)
    assert lines[waves + 1] == "- Dependencies: 2 declared · 1 unbacked (S-2→S-1)"
    # The schedule is unchanged: the unbacked edge is still honoured.
    assert led["delivery"]["waves"] == [["S-1"], ["S-2", "S-3"]]

    assert terminal.dependencies_status_line(led) == (
        "**Dependencies:** 2 declared · 1 unbacked (S-2→S-1) — an unbacked edge is honoured by the "
        "schedule and costs its dependent a later wave; nothing in the record backs it"
    )
    assert terminal.dependencies_status_line({}) == ""


def test_the_architect_is_told_what_a_dependency_is_for() -> None:
    text = PROMPT.read_text(encoding="utf-8")
    assert "runs once" not in text and "Nothing schedules from" not in text
    step = text[text.index("4. ") :]
    for phrase in (
        "creates or rewrites",
        "introduces",
        "test class",
        "later wave",
        "Landing order",
    ):
        assert phrase in step, phrase


def test_the_flow_document_prints_the_dependencies_clause(tmp_path: Path) -> None:
    from autonomous_agent.harness.abx_flow import collect, render
    from tests.harness.test_abx_flow import _synthetic_run

    run = _synthetic_run(tmp_path)
    trace = next(run.glob("aa-runs/*/trace.jsonl"))
    with trace.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "node": "design_gate",
                    "phase": "dependencies",
                    "edges": 2,
                    "backed": 1,
                    "unbacked": [{"from": "S-2", "to": "S-1", "waves_cost": 1}],
                    "widest_without_unbacked": 2,
                }
            )
            + "\n"
        )
    text = render(collect(run))
    gate = next(ln for ln in text.splitlines() if "`design_gate`" in ln)
    assert "dependencies 2 declared · 1 unbacked" in gate


def test_exit_criteria_dependencies_are_inputs_not_landing_order(tmp_path: Path) -> None:
    """The fixtures classify as stated, and the prompt says what an edge is for and what it costs."""
    t0149 = dependency_backing(_fixture("design_t0149_contacts_limit.json"))
    assert _unbacked(t0149) == {("S-2", "S-1"): 1} and ("S-3", "S-2") in _edges(t0149)
    t0019 = dependency_backing(_fixture("design_t0019_contacts_limit.json"))
    assert t0019.declared == 2 and t0019.unbacked == []
    assert "runs once" not in PROMPT.read_text(encoding="utf-8")
