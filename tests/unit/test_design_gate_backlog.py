"""`design_gate` writes the design backlog.

On accept, after `ledger["delivery"]` and before the exit event, the gate builds `design_backlog(design,
schedule)`, writes `DESIGN_BACKLOG.md` and one `design_tasks/<story id>.md` per story into the run directory,
stores the structured backlog under `ledger["design_backlog"]`, and announces it once in the trace as
`design_gate`/`design_backlog` with three counts. The backlog is not in the accept payload, the refusal
payload keeps its two keys, and a rendering failure is a finding on the backlog, never a refusal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, Impact
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes import design_gate as design_gate_module
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY, delivery_schedule
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DESIGN_TASKS_DIR,
    DesignBacklog,
    design_backlog,
    render_design_backlog,
    render_design_task,
    task_document,
)
from autonomous_agent.nodes.design_gate import (
    DESIGN_KEY,
    build_design_gate,
    design_ready,
    design_rejected,
)
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.terminal import HALT_REASON_KEY
from tests.unit.test_design_gate import GUIDANCE, _state, design, story

RUN_ID = "r1"


def _ledger(tmp_path: Path, requirement_ids: list[str] | None = None) -> RunLedger:
    """A ledger as `req_gate` leaves it, as `test_design_gate._ledger` builds it."""
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, RUN_ID)
    led["requirement_ids"] = requirement_ids or ["R-1"]
    led[REQUIREMENTS_KEY] = [
        {"id": rid, "statement": f"the system shall {rid}", "acceptance_criteria": [f"{rid}.1 so"]}
        for rid in led["requirement_ids"]
    ]
    return led


#: An impact S-2 repairs, so one task file has a blast-radius line and the others say "none".
RADIUS = BlastRadius(
    changed=["x::A.b"],
    traced=["x::A.b#2:ab"],
    impacts=[
        Impact(
            component="y::C.d",
            service="y",
            files=["y/c.py"],
            effect="reads the field the change drops",
            repaired_by="S-2",
        )
    ],
    summary="A.b changes; C.d in y breaks and S-2 repairs it",
)


def _subject() -> Design:
    """Three stories: S-1 is a P0 the other two are gated behind, S-2 depends on S-1, S-3 is free.

    Written in an order the schedule reorders (S-3 before S-2), so the rows' order is visibly the
    schedule's and not the design's.
    """
    s1 = story("S-1").model_copy(update={"priority": "P0", "effort": "~1h"})
    s2 = story("S-2", ["S-1"]).model_copy(update={"writes_under": ["svc-b/"]})
    s3 = story("S-3")
    return Design(markdown="# d", stories=[s1, s3, s2], guidance=GUIDANCE, blast_radius=RADIUS)


def _events(led: RunLedger, phase: str) -> list[dict[str, object]]:
    return [e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == phase]


async def test_accept_writes_the_backlog_and_one_task_file_per_story(tmp_path: Path) -> None:
    """The two artifacts, in the run directory, rendered from the backlog the gate stored: the table
    with one row per story in schedule order, and one task file per story with the template's
    headings and the blast-radius impact the story repairs."""
    led = _ledger(tmp_path)
    subject = _subject()

    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    run_dir = Path(led["run_dir"])
    document = (run_dir / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    assert document.startswith(f"# Design backlog — run `{RUN_ID}`\n")
    assert (
        "| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |"
        in document
    )
    rows = [line for line in document.splitlines() if line.startswith("| S-")]
    assert [row.split(" | ")[0].lstrip("| ") for row in rows] == [
        "S-1",
        "S-3",
        "S-2",
    ], "one row per story, in the delivery schedule's order — not the design's"
    assert "| S-1 | [S-1](design_tasks/S-1.md) | S-1 | P0 | — | ~1h | not-started |" in document
    assert "| S-2 | [S-2](design_tasks/S-2.md) | S-2 | P1 | S-1 | — | not-started |" in document
    # The document is the rendering of the backlog the ledger holds — one shape, two places.
    backlog = DesignBacklog.from_dict(led[DESIGN_BACKLOG_KEY])
    assert document == render_design_backlog(backlog, run_id=RUN_ID)

    tasks_dir = run_dir / DESIGN_TASKS_DIR
    assert sorted(p.name for p in tasks_dir.iterdir()) == ["S-1.md", "S-2.md", "S-3.md"]
    for item in subject.stories:
        text = (tasks_dir / f"{item.id}.md").read_text(encoding="utf-8")
        assert text.startswith(f"# {item.id}: {item.id}\n")
        for heading in ("## Goal", "## Depends-On", "## Context", "## Steps", "## Files"):
            assert f"\n{heading}\n" in text, (item.id, heading)
        assert "\n## Log\n" in text, item.id
        assert "## Tests" not in text and "## Acceptance" not in text, item.id
        assert text == render_design_task(backlog, item, RADIUS.impacts), item.id
    two = (tasks_dir / "S-2.md").read_text(encoding="utf-8")
    assert "y::C.d" in two and "reads the field the change drops" in two
    assert "- S-1" in two.split("## Depends-On")[1].split("## Context")[0]
    assert "- `svc-b/`" in two.split("## Files")[1].split("## Log")[0]
    one = (tasks_dir / "S-1.md").read_text(encoding="utf-8")
    assert "- Priority: P0 · Effort: ~1h" in one
    assert "Blast radius repaired here: none" in one


async def test_accept_stores_the_backlog_on_the_ledger_and_traces_it(tmp_path: Path) -> None:
    """`ledger["design_backlog"]` is the structured backlog (`as_dict`, so it survives the JSON round
    trip a resumed run puts it through) built from the schedule the gate itself recorded; the trace
    carries exactly one `design_backlog` event with the three counts, and the exit event is still the
    first `design_gate` event in the log."""
    led = _ledger(tmp_path)
    subject = _subject()

    await build_design_gate(led).invoke_async(subject.model_dump_json(), led)

    stored = led[DESIGN_BACKLOG_KEY]
    assert isinstance(stored, dict)
    backlog = DesignBacklog.from_dict(json.loads(json.dumps(stored)))
    assert backlog.order == ["S-1", "S-3", "S-2"] == led[DELIVERY_KEY]["order"]
    assert [row.id for row in backlog.rows] == backlog.order
    assert [row.status for row in backlog.rows] == ["not-started"] * 3
    assert backlog.row("S-1").priority == "P0" and backlog.row("S-1").effort == "~1h"
    assert backlog.row("S-2").depends_on == ["S-1"]
    assert backlog.waves == delivery_schedule(subject).waves
    assert backlog.findings == []
    # The same backlog `design_backlog` computes from the recorded schedule, dates aside.
    expected = design_backlog(subject, led[DELIVERY_KEY])
    assert [(r.id, r.priority, r.depends_on) for r in backlog.rows] == [
        (r.id, r.priority, r.depends_on) for r in expected.rows
    ]

    events = _events(led, "design_backlog")
    assert events == [
        {
            "node": "design_gate",
            "phase": "design_backlog",
            "tasks": 3,
            # S-1 is the one open P0, so it is the only row `ready` offers.
            "ready": 1,
            "p0": 1,
        }
    ]
    first = next(e for e in read_trace(led) if e["node"] == "design_gate")
    assert first["phase"] == "exit", "the exit event stays the first design_gate event in the log"
    assert len(_events(led, "exit")) == 1


async def test_the_three_exits_and_the_payload_keys_are_unchanged(tmp_path: Path) -> None:
    """The accept payload is a hand-off note without the backlog, and both predicates read it as
    accepted; each of the four ways to a refusal keeps exactly its two keys, writes no backlog, stores
    no ledger key and announces no event."""
    led = _ledger(tmp_path)
    result = await build_design_gate(led).invoke_async(_subject().model_dump_json(), led)
    payload = payload_of(result.results["design_gate"])
    assert "# Hand-off from design_gate" in payload
    assert DESIGN_BACKLOG_KEY not in payload and DESIGN_BACKLOG_KEY in led
    assert DESIGN_KEY in led and DELIVERY_KEY in led and REQUIREMENTS_KEY in led
    assert design_ready(_state(payload), invocation_state={}) is True
    assert design_rejected(_state(payload), invocation_state={}) is False

    refused = _ledger(tmp_path / "refused", ["R-1", "R-2"])
    refusals = {
        "uncovered requirement": design(story("S-1", reqs=["R-1"])).model_dump_json(),
        "unknown citation": design(story("S-1", reqs=["R-1", "R-2", "R-9"])).model_dump_json(),
        "undeliverable test plan": design(
            story(
                "S-1",
                reqs=["R-1", "R-2"],
                test_plan=[
                    "git diff --name-only: every path is inside the ts-station-service repo."
                ],
            )
        ).model_dump_json(),
        "unreadable payload": "The design is, broadly, to add validation.",
    }
    for why, text in refusals.items():
        result = await build_design_gate(refused).invoke_async(text, refused)
        payload = json.loads(payload_of(result.results["design_gate"]))
        assert sorted(payload) == sorted([HALT_REASON_KEY, "detail"]), why
        assert design_rejected(_state(payload), invocation_state={}) is True, why
    run_dir = Path(refused["run_dir"])
    assert not (run_dir / DESIGN_BACKLOG_DOCUMENT).exists()
    assert not (run_dir / DESIGN_TASKS_DIR).exists()
    assert DESIGN_BACKLOG_KEY not in refused
    assert _events(refused, "design_backlog") == []


async def test_a_rendering_failure_is_a_finding_not_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing here raises into a paid design: a task file that cannot be rendered is a finding on
    the backlog — named in `DESIGN_BACKLOG.md`'s `## Findings` and on the ledger — the other task files
    are still written, the event still counts every row, and the design is still accepted. When the
    table itself cannot be rendered the document still exists and names the failure."""
    led = _ledger(tmp_path)
    real_render_task = design_gate_module.render_design_task

    def explode_on_s2(
        backlog: DesignBacklog, item: object, impacts: object, **kwargs: object
    ) -> str:
        if getattr(item, "id", None) == "S-2":
            raise RuntimeError("a template field went missing")
        return real_render_task(backlog, item, impacts, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(design_gate_module, "render_design_task", explode_on_s2)

    result = await build_design_gate(led).invoke_async(_subject().model_dump_json(), led)

    payload = payload_of(result.results["design_gate"])
    assert "# Hand-off from design_gate" in payload  # the note
    assert design_ready(_state(payload), invocation_state={}) is True
    run_dir = Path(led["run_dir"])
    assert sorted(p.name for p in (run_dir / DESIGN_TASKS_DIR).iterdir()) == ["S-1.md", "S-3.md"]
    document = (run_dir / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    findings = document.split("## Findings")[1]
    assert task_document("S-2") in findings and "RuntimeError" in findings
    assert "a template field went missing" in findings
    backlog = DesignBacklog.from_dict(led[DESIGN_BACKLOG_KEY])
    assert len(backlog.findings) == 1 and "S-2" in backlog.findings[0]
    assert [row.id for row in backlog.rows] == ["S-1", "S-3", "S-2"], "the row is still there"
    (event,) = _events(led, "design_backlog")
    assert (event["tasks"], event["ready"], event["p0"]) == (3, 1, 1)
    assert len(_events(led, "exit")) == 1

    # The table renderer itself failing: the document still exists and says why, the run is accepted.
    monkeypatch.setattr(design_gate_module, "render_design_task", real_render_task)

    def explode_table(*_args: object, **_kwargs: object) -> str:
        raise ValueError("a cell would not format")

    monkeypatch.setattr(design_gate_module, "render_design_backlog", explode_table)
    other = _ledger(tmp_path / "table")
    result = await build_design_gate(other).invoke_async(_subject().model_dump_json(), other)
    payload = payload_of(result.results["design_gate"])  # the note
    assert design_ready(_state(payload), invocation_state={}) is True
    document = (Path(other["run_dir"]) / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    assert document.startswith(f"# Design backlog — run `{RUN_ID}`\n")
    assert "ValueError" in document and "a cell would not format" in document
    assert "S-1" in document and "S-3" in document and "S-2" in document, "the rows are named"
    assert (Path(other["run_dir"]) / DESIGN_TASKS_DIR / "S-2.md").is_file()
    stored = DesignBacklog.from_dict(other[DESIGN_BACKLOG_KEY])
    assert any("ValueError" in finding for finding in stored.findings)
    assert len(_events(other, "design_backlog")) == 1
