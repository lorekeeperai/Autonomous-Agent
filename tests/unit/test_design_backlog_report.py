"""The design backlog reaches the human — the refusal detail, the single path, the report.

What is pinned:

- a `PARTIAL_FAN_OUT` refusal whose record carries `failed`/`attempts`/`stopped` names the failed
  stories with their attempt count and last error, and says that dispatch stopped — under the **existing**
  reason, so the ten stay ten;
- on the single-Developer path `task_gate` fills the backlog from the delivery account it just wrote (built →
  `done`, partial → `started` with `partial` in the comment, not built → `not-started` with the `unfinished`
  reason), re-renders `DESIGN_BACKLOG.md` and the task files, and traces it once;
- `status.md` gains `## Design backlog` between `## Delivery` and `## Implementation`, and a `PARTIAL_FAN_OUT`
  `HALT.md` carries the same summary.

Nothing here verifies work: every status is the Developer's own report, exactly as the delivery account is.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.contracts import Design, Unfinished
from autonomous_agent.ledger import RunLedger, read_trace, write_artifact
from autonomous_agent.nodes import terminal as _term
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY, delivery_schedule
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DONE,
    ERROR,
    STARTED,
    DesignBacklog,
    design_backlog,
    set_status,
    task_document,
)
from autonomous_agent.nodes.task_gate import _partial_fan_out_detail, build_task_gate
from autonomous_agent.nodes.terminal import (
    DESIGN_BACKLOG_HEADING,
    HALT_REASON_KEY,
    PARTIAL_FAN_OUT,
    build_run_report,
    halt_body,
)
from tests.unit.test_segments import story
from tests.unit.test_task_gate import (
    BLAST_RADIUS,
    GUIDANCE,
    _ledger,
    _partial,
    _wrapper,
    _write,
    implementation,
    plan,
    task,
)
from tests.unit.test_terminal_nodes import _design_gate, _req_gate
from tests.unit.test_terminal_nodes import _ledger as _report_ledger

# --- fixtures -----------------------------------------------------------------------------------


def _design(*idents: str) -> Design:
    return Design(
        markdown="## Overview\n\nOne service.\n",
        stories=[story(ident) for ident in idents],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _now() -> str:
    return "22/09/2026 15:00"


def _one_done_one_failed() -> DesignBacklog:
    """The backlog the dispatcher leaves behind when S1's child returned a plan and S2's failed thrice."""
    design = _design("S1", "S2")
    backlog = design_backlog(design, delivery_schedule(design), now=_now)
    backlog = set_status(backlog, "S1", STARTED, note="attempt 1 of 3", now=_now)
    backlog = set_status(
        backlog,
        "S1",
        DONE,
        note="the child returned a plan",
        comment="2/2 tasks ticked · 1 file",
        now=_now,
    )
    backlog = set_status(backlog, "S2", STARTED, note="attempt 1 of 3", now=_now)
    return set_status(
        backlog,
        "S2",
        ERROR,
        note="RuntimeError: boom",
        comment="failed after 3 attempts: RuntimeError: boom",
        now=_now,
    )


def _section(document: str, heading: str) -> str:
    assert heading in document, document
    return document.split(heading, 1)[1].split("\n## ", 1)[0]


# --- the refusal detail --------------------------------------------------------------------------


def test_partial_fan_out_detail_names_the_failed_stories_and_attempts(tmp_path: Path) -> None:
    """The record the dispatcher writes — `failed`, `attempts`, `stopped` — is what the "Why" reads:
    which story failed, after how many attempts, with what last error, and that no new child was
    started after it. A record without the three keys renders without that detail, and the
    reason is `PARTIAL_FAN_OUT` on both."""
    record = _partial(failed=["S2"], attempts={"S1": 1, "S2": 3}, stopped=True)

    detail = _partial_fan_out_detail(record, implementing=False)

    assert "`S2` (3 attempts)" in detail
    assert "RuntimeError: the provider hung up" in detail
    assert "no new Developer was started" in detail
    before = _partial_fan_out_detail(_partial(), implementing=False)
    assert "attempts)" not in before and "no new Developer was started" not in before

    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))
    result = build_task_gate(led, settings).func(_wrapper(surviving, record), led)
    assert result[HALT_REASON_KEY] == PARTIAL_FAN_OUT
    assert "`S2` (3 attempts)" in result["detail"]


# --- the single-Developer path -------------------------------------------------------------------


async def test_the_single_developer_path_fills_statuses_from_the_delivery_account(
    tmp_path: Path,
) -> None:
    """No fan-out record in the payload, a backlog on the ledger: the gate maps the account it has just
    written onto the rows — built → `done`, partial → `started` (comment says `partial`), not built →
    `not-started` with the Developer's `unfinished` reason — re-renders the document and the task files
    (their `## Log` carries the change), stores the rows, and traces the counts once."""
    led, settings = _ledger(
        tmp_path, implement_code=True, requirement_ids=["R-1"], story_ids=["S1", "S2", "S3"]
    )
    design = _design("S1", "S2", "S3")
    write_artifact(led, "design.json", design.model_dump_json(indent=2))
    schedule = delivery_schedule(design)
    led[DELIVERY_KEY] = schedule.as_dict()
    led[DESIGN_BACKLOG_KEY] = design_backlog(design, schedule, now=_now).as_dict()
    _write(Path(led["workspace"]), "src/a.py", "tests/test_a.py")
    subject = plan(
        task("T-1", stories=["S1"], done=True),
        task("T-2", stories=["S2"], done=True),
        task("T-3", stories=["S2"]),
        task("T-4", stories=["S3"]),
        implementation=implementation(files_added=["src/a.py"]),
        unfinished=[
            Unfinished(story_id="S2", reason="waits on the schema"),
            Unfinished(story_id="S3", reason="out of budget"),
        ],
    )

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    assert HALT_REASON_KEY not in json.loads(payload_of(result.results["task_gate"]))
    rows = {row["id"]: row for row in led[DESIGN_BACKLOG_KEY]["rows"]}
    assert rows["S1"]["status"] == DONE
    assert rows["S2"]["status"] == STARTED and "partial" in rows["S2"]["comment"]
    # A story the account calls `not built` is a `not-built` row: the child ran and built nothing.
    assert rows["S3"]["status"] == "not-built" and "out of budget" in rows["S3"]["comment"]
    run_dir = Path(led["run_dir"])
    document = (run_dir / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    assert "| done |" in document and "| started |" in document and "| not-built |" in document
    assert "waits on the schema" in (run_dir / task_document("S2")).read_text(encoding="utf-8")
    events = [
        e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "design_backlog"
    ]
    assert len(events) == 1
    assert (events[0]["done"], events[0]["started"], events[0]["not_started"]) == (1, 1, 0)
    assert events[0]["not_built"] == 1, "26/09/2026, AA-240: the event counts the fifth status"


# --- the report and the halt ---------------------------------------------------------------------


async def test_status_md_carries_the_design_backlog_section(tmp_path: Path) -> None:
    """Counts per status, the failed stories with what the row's comment says (attempts and reason), the
    pointer to the document — between `## Delivery` and `## Implementation`. A ledger without a backlog
    says **not recorded** rather than rendering an empty table."""
    led: RunLedger = _report_ledger(tmp_path)
    _req_gate(led, "R-1")
    _design_gate(led, {"S1": ["R-1"], "S2": ["R-1"]})
    led[DESIGN_BACKLOG_KEY] = _one_done_one_failed().as_dict()

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    section = _section(status, DESIGN_BACKLOG_HEADING)
    assert "done 1" in section and "error 1" in section and "not-started 0" in section
    assert "`S2`" in section and "failed after 3 attempts: RuntimeError: boom" in section
    assert DESIGN_BACKLOG_DOCUMENT in section
    assert status.index("## Delivery") < status.index(DESIGN_BACKLOG_HEADING)
    assert status.index(DESIGN_BACKLOG_HEADING) < status.index("## Implementation")

    bare: RunLedger = _report_ledger(tmp_path / "bare")
    _req_gate(bare, "R-1")
    await build_run_report(bare).invoke_async("{}", bare)
    bare_status = (Path(bare["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert "**not recorded**" in _section(bare_status, DESIGN_BACKLOG_HEADING)


def _one_done_one_not_built() -> DesignBacklog:
    """S1 built, S2 returned a plan that built nothing."""
    design = _design("S1", "S2")
    backlog = design_backlog(design, delivery_schedule(design), now=_now)
    backlog = set_status(
        backlog,
        "S1",
        DONE,
        note="the child returned a plan",
        comment="3/3 tasks ticked · 4 files",
        now=_now,
    )
    return set_status(
        backlog,
        "S2",
        "not-built",
        note="the child returned a plan and built nothing",
        comment="0/15 tasks ticked · 0 files",
        now=_now,
    )


async def test_status_md_lists_the_not_built_stories(tmp_path: Path) -> None:
    """The section counts the `not-built` status and names the `not-built` rows with their
    comments under `**Not built:**`, beside `**Failed:**` - a reader of `status.md` sees which story the
    Developer returned a plan for and did not build."""
    led: RunLedger = _report_ledger(tmp_path)
    _req_gate(led, "R-1")
    _design_gate(led, {"S1": ["R-1"], "S2": ["R-1"]})
    led[DESIGN_BACKLOG_KEY] = _one_done_one_not_built().as_dict()

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    section = _section(status, DESIGN_BACKLOG_HEADING)
    assert "done 1" in section and "not-built 1" in section and "error 0" in section
    assert "**Not built:**" in section
    assert "`S2`" in section and "0/15 tasks ticked · 0 files" in section
    assert "**Failed:** none." in section


def test_a_partial_fan_out_halt_carries_the_backlog_summary(tmp_path: Path) -> None:
    """The same summary, in `HALT.md`, after `## Why` and before the artifact trail — so the human who
    reads why the run stopped also reads which stories were built before it did."""
    led: RunLedger = _report_ledger(tmp_path)
    led[DESIGN_BACKLOG_KEY] = _one_done_one_failed().as_dict()

    body = halt_body(led, PARTIAL_FAN_OUT, "the dispatcher stopped")

    assert DESIGN_BACKLOG_HEADING in body
    assert "`S2`" in body and "failed after 3 attempts: RuntimeError: boom" in body
    assert (
        body.index("## Why") < body.index(DESIGN_BACKLOG_HEADING) < body.index("## Artifact trail")
    )


def test_the_halt_reasons_are_still_ten() -> None:
    """The refusal is `PARTIAL_FAN_OUT`, one of the ten reasons; the design backlog adds none."""
    every_reason = set(_term.KEPT_THROUGH_COMPLETION) | set(_term.SUPERSEDED_BY_COMPLETION)
    assert len(every_reason) == 10, sorted(every_reason)
    assert PARTIAL_FAN_OUT in every_reason
