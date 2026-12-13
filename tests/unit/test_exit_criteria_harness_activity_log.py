"""End-to-end test of the harness activity log.

Three claims, one per layer:

1. events round-trip through `append` / `read_events` / `spans`, and the `mark` CLI creates a
   run directory the harness has not made yet (`--runs-root` + `--run-id`);
2. on a stubbed run (every pre-spend seam faked, stand-in trials; the fakes of
   `tests/harness/test_harness_activity_events.py`) the harness writes its preflight, arm, gate,
   score and `harness_exit` events as actor `harness`;
3. the architecture document and the gotchas carry the paragraph naming the modules and the file.

Every run directory here is under `tmp_path`; the documents are read from the checkout.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autonomous_agent.harness import activity_log
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.activity_log import LOG_NAME, append, read_events, spans
from tests.harness.test_harness_activity_events import _drive, _harness_events

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("docs/architecture.md", "docs/gotchas.md")
MODULES = ("activity_log", "flow_facts", "flow_gantt")


# --- helpers --------------------------------------------------------------------------------------


def _paragraph_with(text: str, *needles: str) -> str:
    """The first blank-line-delimited paragraph of `text` naming every needle, else a failure."""
    for paragraph in re.split(r"\n\s*\n", text):
        if all(needle in paragraph for needle in needles):
            return paragraph
    raise AssertionError(f"no paragraph names all of {needles}")


# --- 1. the log ------------------------------------------------------------------------------------


def test_events_round_trip_and_the_cli_creates_the_run_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    written = [
        append(run_dir, "agent", "cleanup", "start"),
        append(run_dir, "agent", "cleanup.leftovers", "start"),
        append(run_dir, "agent", "cleanup.leftovers", "end", note="3 dirs, 12 MB"),
        append(run_dir, "agent", "cleanup", "end", data={"freed_gb": "20"}),
        append(run_dir, "agent", "harness_exit", "mark", note="exit 0 PASS"),
        append(run_dir, "harness", "arm.a", "start"),
    ]
    assert (run_dir / LOG_NAME).is_file()
    assert read_events(run_dir) == written

    by_step = {(s.actor, s.step): s for s in spans(written)}
    cleanup = by_step[("agent", "cleanup")]
    assert cleanup.kind == "span" and cleanup.data == {"freed_gb": "20"}
    assert cleanup.seconds is not None and cleanup.seconds >= 0
    assert by_step[("agent", "cleanup.leftovers")].note == "3 dirs, 12 MB"
    assert by_step[("agent", "harness_exit")].kind == "instant"
    assert by_step[("harness", "arm.a")].kind == "open", "the harness's start is still open"

    # The pre-launch form: the run directory does not exist yet; the CLI creates it.
    runs_root = tmp_path / "runs-root"
    code = activity_log.main(
        [
            "--runs-root",
            str(runs_root),
            "--run-id",
            "smoketest-demo-02102026T1400",
            "mark",
            "credentials",
            "end",
            "--note",
            "bedrock expires 2026-10-02T23:59, store expires 2026-10-03T07:00",
        ]
    )
    assert code == 0
    (event,) = read_events(runs_root / "smoketest-demo-02102026T1400")
    assert (event.actor, event.step, event.phase) == ("agent", "credentials", "end")
    assert event.note is not None and "expires" in event.note


# --- 2. the harness --------------------------------------------------------------------------------


def test_the_harness_writes_preflight_arm_gate_score_and_exit_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _drive(tmp_path, monkeypatch, maven=True) == abx_benchmark.EXIT_OK
    events = _harness_events(tmp_path)
    steps = {(e.step, e.phase) for e in events}
    for preflight in ("lorekeeper", "imds", "store_probe", "credentials"):
        assert {(f"preflight.{preflight}", "start"), (f"preflight.{preflight}", "end")} <= steps
    for arm in ("a", "b", "x"):
        assert {
            (f"arm.{arm}", "start"),
            (f"arm.{arm}", "end"),
            (f"gate.{arm}", "start"),
            (f"gate.{arm}", "end"),
            (f"score.{arm}", "mark"),
        } <= steps, arm
    assert events[-1].step == "harness_exit" and events[-1].phase == "mark"
    assert events[-1].data == {"verdict": "PASS", "exit": "0"}
    assert not [s for s in spans(events) if s.kind == "open"], "nothing left open"


# --- 3. the docs ------------------------------------------------------------------------------------


def test_the_docs_carry_the_paragraph() -> None:
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        lines = [
            line
            for line in text.splitlines()
            if "activity_log" in line and "harness-activity.jsonl" in line
        ]
        assert lines, f"{name}: no line names activity_log and harness-activity.jsonl"
        paragraph = _paragraph_with(text, "activity_log", "harness-activity.jsonl")
        for module in MODULES:
            assert module in paragraph, f"{name}: the paragraph does not name {module}"
    gotchas = (ROOT / "docs/gotchas.md").read_text(encoding="utf-8")
    paragraph = _paragraph_with(gotchas, "activity_log", "harness-activity.jsonl")
    assert "colon" in paragraph and "05m03s" in paragraph and "05:03" in paragraph
    assert "falls back" in paragraph or "fallback" in paragraph


# --- the three claims together ---------------------------------------------------------------------


def test_exit_criteria_harness_activity_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Events round-trip
    through `append`/`read_events`/`spans`; the harness writes its preflight, arm, gate, score and
    exit events on a stubbed run; the documents carry the paragraph.
    """
    test_events_round_trip_and_the_cli_creates_the_run_dir(tmp_path / "log")
    test_the_harness_writes_preflight_arm_gate_score_and_exit_events(
        tmp_path / "harness", monkeypatch
    )
    test_the_docs_carry_the_paragraph()
