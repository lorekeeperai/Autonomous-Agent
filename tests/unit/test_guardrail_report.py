"""`status.md` reports the reads the guardrail relocated: a `## Guardrail` section with the count
and up to ten `from → to` lines, read from the
`guardrail`/`relocated` events of `trace.jsonl`, rendered only when at least one read was relocated -
an absent finding is not a sentence. Reported, never verified: nothing here says the relocated file
was the one the model meant.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.ledger import append_trace
from autonomous_agent.nodes.terminal import GUARDRAIL_HEADING, RESEARCH_HEADING, build_run_report
from tests.unit.test_terminal_nodes import _design_gate, _ledger, _req_gate, _task, _task_gate


def _relocation(raw: str, to: str, *, seq: int, role: str = "developer[S-6]") -> dict[str, object]:
    return {
        "node": "guardrail",
        "phase": "relocated",
        "role": role,
        "tool": "file_editor",
        "command": "view",
        "from": raw,
        "to": to,
        "seq": seq,
    }


def _plan(led: object) -> None:
    _req_gate(led, "R1")  # type: ignore[arg-type]
    _design_gate(led, {"S1": ["R1"]})  # type: ignore[arg-type]
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])  # type: ignore[arg-type]


async def test_status_renders_the_guardrail_section_when_reads_were_relocated(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    _plan(led)
    append_trace(
        led,
        _relocation(
            "/workspace/ts-order-service/src/A.java", "ts-order-service/src/A.java", seq=12
        ),
    )
    append_trace(
        led,
        _relocation("/nowhere/B.java", "ts-x/B.java", seq=13, role="developer[S-7]"),
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert GUARDRAIL_HEADING == "## Guardrail"
    assert GUARDRAIL_HEADING in status
    assert "**Relocated reads:** 2" in status
    assert (
        "- `/workspace/ts-order-service/src/A.java` → `ts-order-service/src/A.java` "
        "(developer[S-6], file_editor view)" in status
    )
    assert "- `/nowhere/B.java` → `ts-x/B.java` (developer[S-7], file_editor view)" in status
    assert status.index(RESEARCH_HEADING) < status.index(GUARDRAIL_HEADING)
    assert status.index(GUARDRAIL_HEADING) < status.index("## Traceability")
    assert "never verified" in status.split(GUARDRAIL_HEADING, 1)[1].split("## Traceability", 1)[0]


async def test_the_guardrail_section_names_at_most_ten_relocations(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _plan(led)
    for n in range(12):
        append_trace(led, _relocation(f"/workspace/ts-x/F{n}.java", f"ts-x/F{n}.java", seq=n))

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    section = status.split(GUARDRAIL_HEADING, 1)[1].split("## Traceability", 1)[0]
    assert "**Relocated reads:** 12" in section
    assert section.count("- `/workspace/ts-x/") == 10
    assert "2 more" in section


async def test_status_has_no_guardrail_section_when_nothing_was_relocated(tmp_path: Path) -> None:
    """No event, no section - and a `tool` event is not a relocation."""
    led = _ledger(tmp_path)
    _plan(led)
    append_trace(
        led,
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer",
            "seq": 1,
            "tool": "file_editor",
            "args": {},
        },
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert GUARDRAIL_HEADING not in status
    assert "Relocated reads" not in status
