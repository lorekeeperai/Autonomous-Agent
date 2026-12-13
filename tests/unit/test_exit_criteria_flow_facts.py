"""End-to-end test of the facts dump and the scripted gantts.

On the synthetic run directory of `tests/harness/test_flow_facts.py` (built under `tmp_path`):
`collect` returns every top-level key and the sub-keys the FLOW document reads; an empty directory
collects without an exception, every key present and null; the four gantts render with `dateFormat
YYYY-MM-DD HH:mm:ss`, no colon in any task label, rows in start order inside each section and the
durations in the operator's label form (`24 s`, `05m03s`, `1h12m16s`); `splice` and `--into` leave the
rest of a FLOW file byte-identical, the close-out's `--only harness` re-render touching one section.
On a recorded run (through `pinned_run`, skipped when absent) `collect` and the four renders
succeed. No path here names the harness's runs directory; the recorded run is reached through the
one helper allowed to.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from autonomous_agent.harness import flow_facts, flow_gantt
from autonomous_agent.harness.activity_log import append, read_events
from tests.harness.recorded_runs import pinned_run
from tests.harness.test_flow_facts import synthetic_run
from tests.harness.test_flow_gantt import _assert_mechanics, _rows

PINNED = "smoketest-contacts-limit-v2-02102026T1305"

#: The keys of the facts dump, top level down.
TOP_LEVEL = {"run", "meta", "arms", "x", "activity"}
META_KEYS = {"started_at", "store_probe_attempts", "task", "arms", "pinned_sha"}
ARM_KEYS = {
    "status",
    "wall_clock_s",
    "bedrock_cost_usd",
    "recall",
    "touched",
    "overreach",
    "gate",
    "baseline_repairs",
    "denied_tool_calls",
    "denial_causes",
    "read_boundary",
    "outside_reach",
    "turns",
    "tool_calls",
    "mcp_calls_executed",
    "mcp_calls_failed",
    "server_status",
    "lorekeeper_first",
    "usage_by_role",
    "finished_at",
    "diff_files",
    "stream",
}
GATE_KEYS = {
    "summary",
    "by_service",
    "newly_passing",
    "regressions",
    "baseline_failures",
    "current_failures",
    "moved_aside",
    "stale_reports_ignored",
}
STREAM_KEYS = {"timeline", "result", "preflight_lines", "repaired_lines", "is_error"}
TIMELINE_ENTRY_KEYS = {"ts", "tool", "head", "result_ts"}
X_KEYS = {
    "containers",
    "artifacts",
    "trace",
    "stories",
    "children",
    "integration",
    "status_md",
    "surefire",
}
CONTAINER_KEYS = {"launched", "exited", "elapsed_s", "attempt", "exit_code"}
ARTIFACTS = {
    "prompt.md",
    "requirements.json",
    "design.json",
    "tasks.json",
    "status.md",
    "DESIGN_BACKLOG.md",
}
TRACE_KEYS = {
    "model_calls",
    "stop_reasons",
    "reask",
    "guardrail_violations",
    "refused",
    "transcript_note",
    "body_elided",
    "content_filtered",
    "retries",
    "malformed",
    "tool_errors",
    "research",
    "test_preflight",
    "integration_unfinished",
    "integration_no_report",
    "build_lock",
    "children_shell",
    "agent_mcp",
    "segment_schedule",
    "segment_exits",
    "dependencies",
    "plan_sketch_ok",
    "reconciled",
}
STORY_KEYS = {"id", "title", "priority", "depends_on", "backlog"}
CHILD_KEYS = {"verification", "repaired_tests", "deviations"}
INTEGRATION_KEYS = {
    "build_ok",
    "compiled",
    "tests_passed",
    "tests_failed",
    "failures",
    "baseline_failing",
    "repaired_tests",
    "did_not_finish",
    "commands",
}
STATUS_MD_KEYS = {"mode", "build", "delivery", "story_verification", "baseline_repairs"}
ACTIVITY_KEYS = {"ts", "actor", "step", "phase", "note", "data"}

#: A duration as a label may carry it: `N s`, `MMmSSs`, `HhMMmSSs` (`flow_gantt.fmt_duration_label`).
LABEL_DURATION = re.compile(
    r"(?<![\w.])(?:(\d+)h)?(\d{1,2})m(\d{2})s(?!\w)|(?<![\w.])(\d+) s(?!\w)"
)
FLOW_HEADINGS = flow_gantt.HEADINGS  # key -> heading, the four in document order


# --- helpers --------------------------------------------------------------------------------------


def _four_blocks(run: Path) -> dict[str, str]:
    facts = flow_facts.collect(run)
    events = read_events(run)
    return {
        "harness": flow_gantt.render(flow_gantt.harness_gantt(facts, events)),
        "x": flow_gantt.render(flow_gantt.arm_x_gantt(facts)),
        "a": flow_gantt.render(flow_gantt.arm_agent_gantt(facts, "a")),
        "b": flow_gantt.render(flow_gantt.arm_agent_gantt(facts, "b")),
    }


def _assert_durations_in_label_form(block: str) -> int:
    """Every duration token in a task label follows the duration rule in its colon-free form;
    returns how many tokens were checked."""
    checked = 0
    for row in _rows(block):
        label = row["label"]
        assert not re.search(
            r"\d+:\d{2}", label
        ), f"a clock or mm:ss duration in a label: {label!r}"
        for match in LABEL_DURATION.finditer(label):
            hours, minutes, secs, plain = match.groups()
            if plain is not None:
                assert int(plain) < 60, f"{plain} s should be mm:ss form: {label!r}"
            else:
                assert int(secs) < 60, label
                assert int(minutes) < 60, label
                if hours is None:
                    assert len(minutes) == 2, f"minutes are zero-padded without hours: {label!r}"
            checked += 1
    return checked


def _flow_text() -> str:
    return (
        "# FLOW 02102026_1305\n\n| arm | status |\n|---|---|\n| a | ok |\n\n"
        "## Header\n\nkept.\n\n"
        + "".join(
            f"{heading}\n\n(rendered by flow_gantt)\n\n" for heading in FLOW_HEADINGS.values()
        )
        + "## Research dispatches\n\nnone.\n\n## Sources\n\n`trials.jsonl`\n"
    )


def _outside_gantts(text: str) -> list[str]:
    """The FLOW text with the body of every gantt section removed — what `--into` must not touch."""
    kept: list[str] = []
    inside = False
    for line in text.split("\n"):
        if line.startswith("## "):
            inside = line in FLOW_HEADINGS.values()
            kept.append(line)
        elif not inside:
            kept.append(line)
    return kept


# --- the facts ------------------------------------------------------------------------------------


def test_collect_returns_every_key_of_r3(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    facts = flow_facts.collect(run)
    assert set(facts) == TOP_LEVEL
    json.loads(json.dumps(facts, default=str))  # the CLI's own serialisation round-trips

    assert META_KEYS <= set(facts["meta"])
    assert set(facts["arms"]) == {"a", "b", "x"}
    for arm, row in facts["arms"].items():
        assert ARM_KEYS <= set(row), (arm, ARM_KEYS - set(row))
        assert GATE_KEYS <= set(row["gate"]), arm
    stream = facts["arms"]["a"]["stream"]
    assert STREAM_KEYS <= set(stream)
    assert stream["timeline"] and all(TIMELINE_ENTRY_KEYS <= set(e) for e in stream["timeline"])
    assert facts["arms"]["a"]["diff_files"]

    x = facts["x"]
    assert X_KEYS <= set(x)
    assert x["containers"] and all(CONTAINER_KEYS <= set(c) for c in x["containers"].values())
    assert ARTIFACTS <= set(x["artifacts"])
    assert TRACE_KEYS <= set(x["trace"]), TRACE_KEYS - set(x["trace"])
    assert x["stories"] and all(STORY_KEYS <= set(s) for s in x["stories"])
    assert x["children"] and all(CHILD_KEYS <= set(c) for c in x["children"].values())
    assert INTEGRATION_KEYS <= set(x["integration"])
    assert STATUS_MD_KEYS <= set(x["status_md"])
    assert "pre_gate" in x["surefire"]
    assert facts["activity"] and all(ACTIVITY_KEYS <= set(e) for e in facts["activity"])


def test_collect_tolerates_every_missing_file(tmp_path: Path) -> None:
    empty = tmp_path / "smoketest-empty-02102026T0000"
    empty.mkdir(parents=True)
    facts = flow_facts.collect(empty)
    assert set(facts) == TOP_LEVEL
    assert facts["meta"] is None and facts["arms"] is None and facts["x"] is None
    assert facts["activity"] == []
    json.dumps(facts, default=str)
    # And a directory that does not exist at all.
    assert set(flow_facts.collect(tmp_path / "no-such-run")) == TOP_LEVEL


# --- the gantts -----------------------------------------------------------------------------------


def test_the_four_gantts_render_under_the_rules(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    # The fixture leaves `arm.a` open; the harness's own end event closes it with the arm's clock,
    # which is the one place a duration is written into a label (`wall_clock_s` → `33m23s`).
    append(
        run,
        "harness",
        "arm.a",
        "end",
        data={"status": "ok", "wall_clock_s": "2003.0"},
        ts="2026-10-02T13:39:03+00:00",
    )
    blocks = _four_blocks(run)
    assert set(blocks) == set(FLOW_HEADINGS)
    checked = 0
    for key, block in blocks.items():
        sections = _assert_mechanics(block)  # dateFormat, no colon, start order, min 1s, lint clean
        # The synthetic run records no arm-B stream: an empty arm-B chart is tolerated.
        if key != "b":
            assert sections, f"an empty {key} chart"
        assert "    dateFormat YYYY-MM-DD HH:mm:ss" in block
        checked += _assert_durations_in_label_form(block)
    assert checked > 0, "no duration was written in any label — nothing was checked"
    assert any("33m23s" in row["label"] for row in _rows(blocks["harness"])), "the arm's clock"

    # The rule itself, both forms.
    assert flow_gantt.fmt_duration(17) == "17 s" and flow_gantt.fmt_duration_label(17) == "17 s"
    assert (
        flow_gantt.fmt_duration(486) == "08:06" and flow_gantt.fmt_duration_label(486) == "08m06s"
    )
    assert flow_gantt.fmt_duration(5986) == "1:39:46"
    assert flow_gantt.fmt_duration_label(5986) == "1h39m46s"
    assert ":" not in flow_gantt.sanitise_label("gate a: 13:05:37 → ok")


def test_splice_and_into_leave_the_rest_byte_identical(tmp_path: Path) -> None:
    flow = _flow_text()
    heading = FLOW_HEADINGS["harness"]
    out = flow_gantt.splice(flow, heading, "BODY")
    head = flow[: flow.index(heading) + len(heading)]
    tail = flow[flow.index(FLOW_HEADINGS["x"]) :]
    assert out.startswith(head) and out.endswith(tail)
    assert "BODY" in out and out.count("(rendered by flow_gantt)") == 3

    run = synthetic_run(tmp_path)
    flow_file = tmp_path / "FLOW-02102026_1305.md"
    flow_file.write_text(flow, encoding="utf-8")
    assert flow_gantt.main([str(run), "--into", str(flow_file)]) == 0
    rendered = flow_file.read_text(encoding="utf-8")
    assert "(rendered by flow_gantt)" not in rendered
    assert rendered.count("```mermaid") == 4
    assert _outside_gantts(rendered) == _outside_gantts(flow)

    # The close-out re-render: `--only harness` rewrites that one section and nothing else.
    assert flow_gantt.main([str(run), "--only", "harness", "--into", str(flow_file)]) == 0
    again = flow_file.read_text(encoding="utf-8")
    cut = FLOW_HEADINGS["x"]
    assert again[again.index(cut) :] == rendered[rendered.index(cut) :]
    assert again.count("```mermaid") == 4


# --- the recorded run -----------------------------------------------------------------------------


def test_collect_and_the_renders_succeed_on_the_recorded_run() -> None:
    run = pinned_run(PINNED)
    facts = flow_facts.collect(run.path)
    assert set(facts) == TOP_LEVEL and facts["meta"]["task"] == "contacts-limit-v2"
    for block in _four_blocks(run.path).values():
        _assert_mechanics(block)
        _assert_durations_in_label_form(block)


# --- every check together --------------------------------------------------------------------------


def test_exit_criteria_flow_facts(tmp_path: Path) -> None:
    """On a synthetic run
    directory `collect` returns every key the FLOW document needs, tolerates every missing file, and
    the four gantts render with no colon in a label, rows in start order, `dateFormat YYYY-MM-DD
    HH:mm:ss`, durations in the operator's format; `splice` leaves the rest of a FLOW file
    byte-identical; on the recorded run (pinned, skipped when absent) `collect` and the renders
    succeed."""
    test_collect_returns_every_key_of_r3(tmp_path / "keys")
    test_collect_tolerates_every_missing_file(tmp_path / "missing")
    test_the_four_gantts_render_under_the_rules(tmp_path / "gantts")
    test_splice_and_into_leave_the_rest_byte_identical(tmp_path / "splice")
    test_collect_and_the_renders_succeed_on_the_recorded_run()
