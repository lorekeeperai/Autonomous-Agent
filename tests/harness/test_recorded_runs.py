"""Tests for ``tests.harness.recorded_runs`` — the one test module allowed to read the corpus.

Everything here runs against a **synthetic** tree built in ``tmp_path``: the helper's reads take a
``root`` so its behaviour is checked without the real runs directory (whose contents grow with
every paid trial and would make these tests the very thing the helper exists to end). The one fact
about the real root asserted here is where ``RUNS_ROOT`` points.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from tests.harness import recorded_runs
from tests.harness.recorded_runs import (
    RULE,
    RUNS_ROOT,
    SWEEP_INVENTORY,
    SWEEP_KINDS,
    DesignRecord,
    JournalRow,
    PlanRecord,
    RunDir,
    StreamRecord,
    TraceRecord,
    _runs_root,
    measure,
    pinned_run,
    pinned_runs,
    render_measurements,
    run_dirs,
    sweep,
    sweep_designs,
    sweep_journal_rows,
    sweep_plans,
    sweep_streams,
    sweep_traces,
)

#: The checkout the helper sits in.
CHECKOUT = Path(recorded_runs.__file__).resolve().parents[2]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


#: A journal row without `arm_naming`, `token_source` and the compile split.
LEGACY_ROW: dict[str, Any] = {
    "task_id": "t",
    "arm": "a",
    "trial": 1,
    "status": "ok",
    "metrics": {"usage": {"input_tokens": 1}},
    "score": {"gate_ran": True, "no_regressions": True},
}
#: A row written by the current harness.
CURRENT_ROW: dict[str, Any] = {
    "task_id": "t",
    "arm": "x",
    "arm_naming": "abx-2026-08-28",
    "trial": 2,
    "status": "timeout",
    "metrics": {"usage": {"input_tokens": 1, "token_source": "graph_result"}},
    "score": {"gate_ran": True, "compiled": True, "no_regressions": True},
}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """Three run directories, one non-run, two well-formed designs and one malformed."""
    root = tmp_path / "corpus"
    (root / "_baselines").mkdir(parents=True)
    (root / "_baselines" / "baseline-x.json").write_text("{}", encoding="utf-8")

    one = root / "run-one"
    _write_lines(one / "trials.jsonl", [json.dumps(LEGACY_ROW), "", json.dumps(CURRENT_ROW)])
    _write_lines(
        one / "stream-a-1.jsonl",
        [
            json.dumps({"type": "assistant", "message": {"content": []}}),
            json.dumps({"type": "result", "modelUsage": {}}),
        ],
    )
    _write_lines(
        one / "stream-b-2.jsonl",
        [json.dumps({"type": "assistant", "message": {"content": []}}), '{"type": "assist'],
    )
    r1 = one / "aa-runs" / "r1"
    _write_json(r1 / "design.json", {"stories": [{"id": f"S{n}"} for n in range(3)]})
    _write_json(r1 / "tasks.json", {"tasks": [{"id": "1"}]})
    _write_json(r1 / "requirements.json", {"requirements": [{"id": "1"}]})
    _write_lines(r1 / "trace.jsonl", [json.dumps({"node": "business", "phase": "start"})])
    _write_json(r1 / "ledger.json", {"implement_code": True})

    two = root / "run-two"
    r2 = two / "aa-runs" / "r2"
    _write_json(r2 / "design.json", {"stories": [{"id": f"S{n}"} for n in range(10)]})
    _write_json(r2 / "tasks.json", {"tasks": []})
    _write_lines(r2 / "trace.jsonl", [json.dumps({"node": "business", "phase": "start"})])
    r3 = two / "aa-runs" / "r3"
    r3.mkdir(parents=True)
    (r3 / "design.json").write_text("{not json", encoding="utf-8")

    (root / "run-empty").mkdir()
    return root


def test_runs_root_is_the_harness_output_directory() -> None:
    """The single literal lives in the helper; everything else reaches the corpus through it."""
    assert RUNS_ROOT.name == "runs"
    assert RUNS_ROOT == CHECKOUT / str(project_config.default("harness.runs_dir"))


def test_run_dirs_exclude_underscore_children(corpus: Path) -> None:
    dirs = run_dirs(corpus)
    assert [d.id for d in dirs] == ["run-empty", "run-one", "run-two"]
    assert all(isinstance(d, RunDir) and d.path == corpus / d.id for d in dirs)


def test_pinned_run_skips_when_absent_and_reads_when_present(corpus: Path) -> None:
    with pytest.raises(pytest.skip.Exception, match="absent-run"):
        pinned_run("absent-run", root=corpus)
    with pytest.raises(pytest.skip.Exception, match="absent-run"):
        pinned_runs(("run-one", "absent-run"), root=corpus)

    one, two = pinned_runs(("run-one", "run-two"), root=corpus)
    assert (one.id, two.id) == ("run-one", "run-two")
    rows = one.journal_rows()
    assert [r.line for r in rows] == [1, 3], "the blank line is skipped, line numbers are real"
    assert one.stream("stream-a-1.jsonl").has_result_event is True
    assert [s.path.name for s in one.streams()] == ["stream-a-1.jsonl", "stream-b-2.jsonl"]
    assert [s.path.name for s in one.streams("stream-a-*.jsonl")] == ["stream-a-1.jsonl"]
    with pytest.raises(pytest.skip.Exception, match="nope.jsonl"):
        one.stream("nope.jsonl")
    with pytest.raises(pytest.skip.Exception, match="trials.jsonl"):
        two.journal_rows()
    assert one.artifact("aa-runs/r1/ledger.json").is_file()
    with pytest.raises(pytest.skip.Exception, match="missing.json"):
        one.artifact("missing.json")


def test_sweep_designs_reports_story_count_and_parse_errors(corpus: Path) -> None:
    designs = sweep_designs(root=corpus)
    assert all(isinstance(d, DesignRecord) for d in designs)
    by_run = {(d.run_id, d.aa_run_id): d for d in designs}
    assert set(by_run) == {("run-one", "r1"), ("run-two", "r2"), ("run-two", "r3")}
    assert by_run[("run-one", "r1")].story_count == 3
    assert by_run[("run-two", "r2")].story_count == 10
    broken = by_run[("run-two", "r3")]
    assert broken.payload is None and broken.story_count is None
    assert broken.error, "an unparseable file is a record with `error`, not a dropped file"
    assert by_run[("run-one", "r1")].error == ""
    assert by_run[("run-one", "r1")].path == corpus / "run-one" / "aa-runs" / "r1" / "design.json"


def test_sweep_streams_tells_result_from_no_result(corpus: Path) -> None:
    streams = sweep_streams(root=corpus)
    assert all(isinstance(s, StreamRecord) for s in streams)
    by_name = {s.path.name: s for s in streams}
    assert set(by_name) == {"stream-a-1.jsonl", "stream-b-2.jsonl"}
    a1, b2 = by_name["stream-a-1.jsonl"], by_name["stream-b-2.jsonl"]
    assert (a1.arm_on_disk, a1.trial, a1.has_result_event) == ("a", 1, True)
    assert (b2.arm_on_disk, b2.trial, b2.has_result_event) == ("b", 2, False)
    assert b2.lines[-1] == '{"type": "assist', "a truncated last line is kept, not fatal"
    assert a1.run_id == b2.run_id == "run-one"


def test_result_billed_reads_the_result_events_model_usage(tmp_path: Path) -> None:
    """``result_billed`` is evidence read from the raw ``result`` event, not from the parser.

    A stream can end in a
    ``result`` event with ``is_error: true`` *after* billed turns - a real ``modelUsage`` (e.g.
    398 input / 222,651 output tokens, 372 turns, $17.00) - which is neither the completed shape nor
    the pre-token 503 whose ``modelUsage`` is ``{}``. The two API-error shapes are told
    apart by whether the result event's ``modelUsage`` is a non-empty mapping: that and only that is
    ``result_billed``. A non-mapping value is not billing evidence, and a stream with no result event
    (a killed ``claude``) reads ``False``.
    """
    root = tmp_path / "corpus"
    run = root / "run-billed"
    turn = json.dumps({"type": "assistant", "message": {"content": []}})
    _write_lines(
        run / "stream-a-1.jsonl",
        [
            turn,
            json.dumps(
                {
                    "type": "result",
                    "is_error": True,
                    "num_turns": 372,
                    "modelUsage": {"m": {"inputTokens": 398, "outputTokens": 222651}},
                }
            ),
        ],
    )
    _write_lines(
        run / "stream-a-2.jsonl",
        [turn, json.dumps({"type": "result", "is_error": True, "modelUsage": {}})],
    )
    _write_lines(run / "stream-a-3.jsonl", [turn, json.dumps({"type": "result", "is_error": True})])
    _write_lines(
        run / "stream-a-4.jsonl",
        [turn, json.dumps({"type": "result", "is_error": True, "modelUsage": "oops"})],
    )
    _write_lines(run / "stream-b-1.jsonl", [turn, turn])

    by_name = {s.path.name: s for s in sweep_streams(root=root)}
    evidence = {
        name: (s.has_result_event, s.result_is_error, s.result_billed)
        for name, s in by_name.items()
    }
    assert evidence == {
        "stream-a-1.jsonl": (True, True, True),
        "stream-a-2.jsonl": (True, True, False),
        "stream-a-3.jsonl": (True, True, False),
        "stream-a-4.jsonl": (True, True, False),
        "stream-b-1.jsonl": (False, False, False),
    }
    assert StreamRecord.__dataclass_fields__["result_billed"].default is False


def test_sweep_journal_rows_carries_the_shape_evidence(corpus: Path) -> None:
    rows = sweep_journal_rows(root=corpus)
    assert all(isinstance(r, JournalRow) for r in rows)
    assert [r.line for r in rows] == [1, 3]
    legacy, current = rows
    assert legacy.run_id == "run-one" and legacy.path.name == "trials.jsonl"
    assert (legacy.status, legacy.arm_on_disk) == ("ok", "a")
    assert legacy.has_arm_naming is False
    assert legacy.has_token_source is False
    assert legacy.has_gate_verdict is True
    assert legacy.has_compiled is False
    assert legacy.payload == LEGACY_ROW
    assert (current.status, current.arm_on_disk) == ("timeout", "x")
    assert current.has_arm_naming is True
    assert current.has_token_source is True
    assert current.has_gate_verdict is True
    assert current.has_compiled is True
    assert legacy.error == current.error == ""


def test_sweep_plans_and_traces_carry_their_sibling_evidence(corpus: Path) -> None:
    plans = {p.aa_run_id: p for p in sweep_plans(root=corpus)}
    assert set(plans) == {"r1", "r2"}, "r3 holds no tasks.json"
    assert all(isinstance(p, PlanRecord) for p in plans.values())
    r1 = plans["r1"]
    assert r1.run_id == "run-one" and r1.path.name == "tasks.json"
    assert r1.payload == {"tasks": [{"id": "1"}]}
    assert r1.requirements_present and r1.design_present
    assert r1.requirements == {"requirements": [{"id": "1"}]}
    assert r1.design is not None and len(r1.design["stories"]) == 3
    assert r1.errors == ()
    r2 = plans["r2"]
    assert not r2.requirements_present and r2.design_present
    assert r2.requirements is None and r2.design is not None
    assert r2.errors == ()

    traces = {t.aa_run_id: t for t in sweep_traces(root=corpus)}
    assert set(traces) == {"r1", "r2"}, "r3 holds no trace.jsonl"
    assert all(isinstance(t, TraceRecord) for t in traces.values())
    assert traces["r1"].path.name == "trace.jsonl"
    assert traces["r1"].ledger == {"implement_code": True}
    assert traces["r1"].ledger_implement_code is True
    assert traces["r2"].ledger is None and traces["r2"].ledger_implement_code is None
    assert traces["r1"].error == traces["r2"].error == ""


def test_a_sweep_over_an_empty_root_skips_and_a_populated_one_never_does(tmp_path: Path) -> None:
    """The one skip a sweep may take: no run directory at all (a fresh clone). Content never skips."""
    empty = tmp_path / "empty"
    (empty / "_baselines").mkdir(parents=True)
    for read in (sweep_designs, sweep_plans, sweep_traces, sweep_journal_rows, sweep_streams):
        with pytest.raises(pytest.skip.Exception, match="no run directory"):
            read(root=empty)
    with pytest.raises(pytest.skip.Exception, match="no run directory"):
        sweep_designs(root=tmp_path / "does-not-exist")

    bare = tmp_path / "bare"
    (bare / "run-with-nothing").mkdir(parents=True)
    assert sweep_designs(root=bare) == []
    assert sweep_plans(root=bare) == []
    assert sweep_traces(root=bare) == []
    assert sweep_journal_rows(root=bare) == []
    assert sweep_streams(root=bare) == []


def test_the_sweep_decorator_registers_kinds_and_every_read_has_a_kind() -> None:
    @sweep("designs", "streams")
    def probe() -> int:
        return 1

    assert probe() == 1, "the decorator returns the function unchanged"
    assert SWEEP_INVENTORY[f"{probe.__module__}::{probe.__qualname__}"] == ("designs", "streams")
    with pytest.raises(ValueError, match="unknown sweep kind"):
        sweep("journals", "moons")

    reads = {
        name
        for name, value in vars(recorded_runs).items()
        if name.startswith("sweep_") and callable(value)
    }
    assert reads == set(SWEEP_KINDS), "every sweep_* read has a kind, and no kind names a ghost"
    assert set(SWEEP_KINDS.values()) == {"designs", "plans", "traces", "journals", "streams"}


# --- measured, not asserted -------------------------------------------------------------------


def test_measure_records_prints_and_returns_the_line(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A figure over the corpus is *measured*: stored with the run count and the date, printed as a
    `note:` line (the suite's "reported rather than failed" channel) and returned for an assertion
    message. A later call with the same label replaces the earlier entry."""
    monkeypatch.setattr(recorded_runs, "MEASUREMENTS", {})
    monkeypatch.setattr(recorded_runs, "RUNS_ROOT", corpus)

    line = measure("designs", designs=2, stories=13, widest_wave=3, critical_paths="2-5")

    entry = recorded_runs.MEASUREMENTS["designs"]
    assert entry["designs"] == 2 and entry["stories"] == 13 and entry["widest_wave"] == 3
    assert entry["critical_paths"] == "2-5"
    assert entry["run_dirs"] == len(run_dirs(corpus)), "the count of run directories rides along"
    assert re.fullmatch(r"\d{2}/\d{2}/\d{4}", str(entry["date"])), "dd/mm/yyyy, from the clock"
    assert line.startswith(
        "note: designs: designs 2 · stories 13 · widest_wave 3 · critical_paths 2-5"
    )
    assert line.endswith(f"(over {entry['run_dirs']} run directories, {entry['date']})")
    assert capsys.readouterr().out.strip() == line, "printed exactly once, as returned"

    measure("designs", designs=1)
    assert recorded_runs.MEASUREMENTS["designs"]["designs"] == 1
    assert "stories" not in recorded_runs.MEASUREMENTS["designs"], "replaced, not merged"


def test_render_measurements_lists_every_label_sorted(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(recorded_runs, "MEASUREMENTS", {})
    monkeypatch.setattr(recorded_runs, "RUNS_ROOT", corpus)
    assert render_measurements() == [], "an empty registry renders nothing"

    traces = measure("traces", traces=4)
    designs = measure("designs", designs=2)
    capsys.readouterr()
    assert render_measurements() == [designs, traces], "one line per label, sorted by label"


def test_runs_root_honours_the_environment_override() -> None:
    """`AA_RECORDED_RUNS_ROOT` points the sweeps at another corpus (the exit-criteria test runs them
    against a one-run root in a subprocess); unset or empty, the root is the harness's own."""
    assert _runs_root({"AA_RECORDED_RUNS_ROOT": "/elsewhere/corpus"}) == Path("/elsewhere/corpus")
    default = _runs_root({})
    assert default == _runs_root({"AA_RECORDED_RUNS_ROOT": ""}), "empty is unset"
    assert default.name == "runs"
    assert default == CHECKOUT / str(project_config.default("harness.runs_dir"))
    assert default == RUNS_ROOT or RUNS_ROOT == Path(
        __import__("os").environ["AA_RECORDED_RUNS_ROOT"]
    ), "RUNS_ROOT is the environment's answer at import time"


def test_the_terminal_summary_hook_writes_the_section_only_when_something_was_measured(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The repository-root `conftest.py` prints every measurement at the end of the run, under one
    heading, so the figures are re-derived from disk on every run rather than frozen in docstrings.
    """
    root_conftest = Path(recorded_runs.__file__).resolve().parents[2] / "conftest.py"
    spec = importlib.util.spec_from_file_location("root_conftest_under_test", root_conftest)
    assert spec is not None and spec.loader is not None, root_conftest
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Reporter:
        def __init__(self) -> None:
            self.lines: list[str] = []

        def write_sep(self, sep: str, title: str) -> None:
            self.lines.append(f"{sep} {title} {sep}")

        def write_line(self, line: str) -> None:
            self.lines.append(line)

    monkeypatch.setattr(recorded_runs, "MEASUREMENTS", {})
    monkeypatch.setattr(recorded_runs, "RUNS_ROOT", corpus)
    silent = Reporter()
    module.pytest_terminal_summary(silent)
    assert silent.lines == [], "nothing measured, nothing written"

    line = measure("plans", plans=2, cross_slice_edges=7)
    capsys.readouterr()
    loud = Reporter()
    module.pytest_terminal_summary(loud)
    assert loud.lines == [f"- {module.HEADING} -", line]
    assert "measured on this checkout, not asserted" in module.HEADING


def test_the_rule_is_the_measured_not_asserted_sentence() -> None:
    assert RULE == (
        "a statement about all recorded runs is an invariant over whatever is on disk today; a "
        "figure is measured and reported, never asserted; an exact figure belongs to a pinned read "
        "that names its run ids and the date"
    )


# --- the fixture run ----------------------------------------------------------------------------

#: What the recorded fixture run may weigh in total, in bytes.
FIXTURE_SIZE_BOUND = 150_000

#: Strings no file of the fixture run may hold: the plugin directory's name (built so this
#: file does not spell it), a home directory, an account id's shape and a cloud resource name.
FIXTURE_FORBIDDEN = (
    re.compile("bench" + "marks"),
    re.compile(r"/home/|/Users/"),
    re.compile(r"\b\d{12}\b"),
    re.compile(r"arn:aws"),
)


def _one_run_root(root: Path, run_id: str) -> Path:
    _write_json(root / run_id / "aa-runs" / "t-x-1" / "design.json", {"stories": [{"id": "S1"}]})
    return root


def test_the_fixture_root_holds_one_run_with_every_shape() -> None:
    """The tracked fixture root holds one run directory with a journal row per arm, a stream with
    a `result` event per agent arm, and a design, a plan, its requirements, a ledger, a run-level
    trace and an agent's trace for the pipeline arm."""
    root = recorded_runs.FIXTURE_ROOT
    assert root == CHECKOUT / "tests" / "fixtures" / "recorded_run"
    (run,) = run_dirs(root)
    assert {row.arm_on_disk for row in sweep_journal_rows(root=root)} == {"a", "b", "x"}
    streams = sweep_streams(root=root)
    assert {s.path.name for s in streams} >= {"stream-a-1.jsonl", "stream-b-1.jsonl"}
    assert all(s.has_result_event for s in streams)
    (design,) = sweep_designs(root=root)
    assert design.error == "" and design.story_count
    (plan,) = sweep_plans(root=root)
    assert plan.errors == () and plan.requirements_present and plan.design_present
    (trace,) = sweep_traces(root=root)
    assert trace.error == "" and trace.ledger is not None and trace.agent_traces
    assert run.aa_runs() == [design.path.parent]


def test_a_sweep_reads_the_fixture_when_the_configured_directory_holds_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A configured directory that is absent, empty or holds only underscore residue: the sweeps
    read the fixture root, and a measurement counts the fixture's run directories. `root=None`
    is the sweeps' default spelled out: every root read here is one this test made."""
    monkeypatch.delenv(recorded_runs.RUNS_ROOT_ENV, raising=False)
    monkeypatch.setattr(recorded_runs, "MEASUREMENTS", {})
    fixture = _one_run_root(tmp_path / "fixture", "fixture-run")
    monkeypatch.setattr(recorded_runs, "FIXTURE_ROOT", fixture)
    residue = tmp_path / "residue"
    (residue / "_baselines").mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    for configured in (tmp_path / "absent", empty, residue):
        monkeypatch.setattr(recorded_runs, "RUNS_ROOT", configured)
        assert recorded_runs.corpus_root() == fixture
        assert [d.run_id for d in sweep_designs(root=None)] == ["fixture-run"]
        assert sweep_plans(root=None) == [] and sweep_traces(root=None) == []
        assert sweep_journal_rows(root=None) == [] and sweep_streams(root=None) == []
        assert measure("designs", designs=1).endswith("(over 1 run directories, " + _today() + ")")
    capsys.readouterr()


def test_the_configured_directory_wins_when_it_holds_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(recorded_runs.RUNS_ROOT_ENV, raising=False)
    monkeypatch.setattr(
        recorded_runs, "FIXTURE_ROOT", _one_run_root(tmp_path / "fixture", "fixture-run")
    )
    configured = _one_run_root(tmp_path / "configured", "real-run")
    monkeypatch.setattr(recorded_runs, "RUNS_ROOT", configured)
    assert recorded_runs.corpus_root() == configured
    assert [d.run_id for d in sweep_designs(root=None)] == ["real-run"]


def test_the_environment_override_wins_over_the_configured_directory_and_the_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The override is the root whatever it holds: a run directory is read, and an override
    without one skips rather than falling back."""
    monkeypatch.setattr(
        recorded_runs, "FIXTURE_ROOT", _one_run_root(tmp_path / "fixture", "fixture-run")
    )
    monkeypatch.setattr(
        recorded_runs, "RUNS_ROOT", _one_run_root(tmp_path / "configured", "real-run")
    )
    override = _one_run_root(tmp_path / "override", "override-run")
    monkeypatch.setenv(recorded_runs.RUNS_ROOT_ENV, str(override))
    assert recorded_runs.corpus_root() == override
    assert [d.run_id for d in sweep_designs(root=None)] == ["override-run"]

    nothing = tmp_path / "nothing"
    nothing.mkdir()
    monkeypatch.setenv(recorded_runs.RUNS_ROOT_ENV, str(nothing))
    assert recorded_runs.corpus_root() == nothing
    with pytest.raises(pytest.skip.Exception, match="no run directory"):
        sweep_designs(root=None)


def test_a_root_handed_to_a_sweep_never_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        recorded_runs, "FIXTURE_ROOT", _one_run_root(tmp_path / "fixture", "fixture-run")
    )
    with pytest.raises(pytest.skip.Exception, match="no run directory"):
        sweep_designs(root=tmp_path / "absent")


def test_a_pinned_read_does_not_fall_back_to_the_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned run is read under the configured directory only: the fixture's own run id, pinned,
    skips when that directory does not hold it."""
    monkeypatch.delenv(recorded_runs.RUNS_ROOT_ENV, raising=False)
    (fixture_run,) = run_dirs(recorded_runs.FIXTURE_ROOT)
    assert not (RUNS_ROOT / fixture_run.id).exists(), "the premise: no real run carries the id"
    with pytest.raises(pytest.skip.Exception, match="is not present in this checkout"):
        pinned_run(fixture_run.id)
    with pytest.raises(pytest.skip.Exception, match="is not present in this checkout"):
        pinned_runs((fixture_run.id,))
    with pytest.raises(pytest.skip.Exception, match="is not present in this checkout"):
        pinned_run(fixture_run.id, root=tmp_path)


def test_the_fixture_is_small_and_names_nothing_it_must_not() -> None:
    files = sorted(p for p in recorded_runs.FIXTURE_ROOT.rglob("*") if p.is_file())
    assert files, "the fixture root holds no file"
    assert sum(p.stat().st_size for p in files) <= FIXTURE_SIZE_BOUND
    for path in files:
        text = path.read_text(encoding="utf-8")
        for forbidden in FIXTURE_FORBIDDEN:
            found = forbidden.search(text) or forbidden.search(
                path.as_posix()[len(str(CHECKOUT)) :]
            )
            assert found is None, f"{path}: {found.group(0) if found else ''}"


def _today() -> str:
    from datetime import UTC, datetime

    return datetime.now(tz=UTC).astimezone().strftime("%d/%m/%Y")
