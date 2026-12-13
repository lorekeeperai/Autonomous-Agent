"""A run stopped by a signal records its sizes, its report, a verdict line and the cost of every
trial it cut.

A stop can arrive with one arm's gate running and the pipeline's trial in its fan-out: the run
still writes its `run sizes` line, its report, its verdict line and its `harness_exit` event,
and the rows hold the finished agent session of the trial in its gate and the pipeline trial's
spend.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import abx_harness, run_stopped
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import JOURNAL_NAME, Trial, already_recorded, load_journal
from autonomous_agent.harness.abx_orchestrator import Journal
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.run_stop import RUN_STOP
from autonomous_agent.harness.task import Task
from tests.harness.report_support import _report

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean() -> Any:
    RUN_STOP.clear()
    run_stopped.LIVE.clear()
    run_stopped.STOP.clear()
    yield
    RUN_STOP.clear()
    run_stopped.LIVE.clear()
    run_stopped.STOP.clear()


def _trial(arm: str, n: int, status: str = "ok", **kw: Any) -> Trial:
    return Trial(task_id="t", arm=arm, trial=n, status=status, **kw)


# --- the registry ------------------------------------------------------------------------------


def test_a_live_trial_is_cut_once_and_its_late_row_is_refused() -> None:
    live = run_stopped.LiveTrials()
    one, two = _trial("a", 2), _trial("x", 2)
    live.start(one)
    live.start(two)
    live.session_ended(one)
    assert [(e.arm, e.trial, e.stage) for e in live.snapshot()] == [
        ("a", 2, run_stopped.STAGE_GATE),
        ("x", 2, run_stopped.STAGE_SESSION),
    ]
    # A trial journalled in the ordinary way is no longer live and was not cut.
    done = _trial("b", 1)
    live.start(done)
    assert live.finish("b", 1) is True
    cut = live.cut_all()
    assert [(e.arm, e.trial) for e in cut] == [("a", 2), ("x", 2)] and live.snapshot() == []
    # The worker of a cut trial journals nothing afterwards.
    assert live.finish("a", 2) is False and live.finish("x", 2) is False


def test_the_wait_ends_when_every_session_ended_or_at_its_bound() -> None:
    live = run_stopped.LiveTrials()
    row = _trial("x", 2)
    live.start(row)
    threading.Timer(0.05, live.session_ended, args=(row,)).start()
    assert run_stopped.wait_for_sessions(live, 5.0, poll_s=0.01) is True
    live.start(_trial("a", 3))
    began = time.monotonic()
    assert run_stopped.wait_for_sessions(live, 0.05, poll_s=0.01) is False
    assert time.monotonic() - began < 2


def test_the_words() -> None:
    assert run_stopped.EXIT_STOPPED == 6 == abx_benchmark.EXIT_STOPPED
    taken = {
        abx_benchmark.EXIT_OK,
        abx_benchmark.EXIT_TRIAL_FAILED,
        abx_benchmark.EXIT_PREFLIGHT,
        abx_benchmark.EXIT_HARNESS_ERROR,
        4,
        abx_benchmark.EXIT_RERENDERED,
    }
    assert run_stopped.EXIT_STOPPED not in taken
    assert run_stopped.stopped_verdict(4, 2) == "STOPPED - 4 trials journalled, 2 cut"
    assert run_stopped.stopped_reason("SIGTERM", "session") == "stopped by SIGTERM in its session"
    assert run_stopped.stopped_reason("SIGTERM", "gate", "ok") == (
        "stopped by SIGTERM before its gate finished (its session had ended `ok`)"
    )


# --- the containers ----------------------------------------------------------------------------


def test_the_runs_containers_are_those_mounting_its_directory_or_carrying_its_label(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "wt-a-2").mkdir(parents=True)
    calls: list[list[str]] = []

    def record(c_id: str, source: str, label: str | None = None) -> dict[str, Any]:
        return {
            "Id": c_id,
            "Config": {"Labels": {run_stopped.RUN_LABEL: label} if label else {}},
            "Mounts": [{"Source": source}],
        }

    inspected = [
        record("arm", str(run_dir / "wt-a-2")),
        record("gate", str(run_dir / "gate-b-2" / "part-one")),
        record("role", "/elsewhere", label="t-x-2"),
        record("foreign", str(tmp_path / "run-other" / "wt-a-1"), label="another"),
    ]

    def runner(argv: list[str], **kw: Any) -> Any:
        calls.append(argv)
        out = "arm\ngate\nrole\nforeign\n" if argv[1] == "ps" else json.dumps(inspected)
        return processes.completed(argv, 0, stdout=out, stderr="")

    removed = run_stopped.remove_containers("docker", run_dir, labels=["t-x-2"], runner=runner)

    assert removed == ["arm", "gate", "role"]
    assert calls[-1] == ["docker", "rm", "-f", "arm", "gate", "role"]
    # No runtime, or a runtime that cannot be asked: nothing, and no error.
    assert run_stopped.remove_containers(None, run_dir, runner=runner) == []

    def broken(argv: list[str], **kw: Any) -> Any:
        raise OSError("no such runtime")

    assert run_stopped.remove_containers("docker", run_dir, runner=broken) == []


# --- a real signal, a stand-in loop --------------------------------------------------------------

LOOP = """
import sys, threading, time
from pathlib import Path
sys.path.insert(0, {repo!r})
from autonomous_agent.harness import run_stopped

out = Path({out!r})

def worker():
    while True:
        time.sleep(0.05)

threading.Thread(target=worker).start()   # not a daemon: only an exit of the process ends it

def close_out(signal_name):
    (out / "started").write_text(signal_name)
    time.sleep({close_s})
    (out / "finished").write_text(signal_name)
    print("run: " + run_stopped.stopped_verdict(4, 2), file=sys.stderr)
    return run_stopped.EXIT_STOPPED

assert run_stopped.STOP.install(close_out)
(out / "ready").write_text("")
while True:
    time.sleep(0.05)
"""


def _loop(tmp_path: Path, close_s: float) -> subprocess.Popen[str]:
    script = tmp_path / "loop.py"
    script.write_text(
        textwrap.dedent(LOOP.format(repo=str(REPO), out=str(tmp_path), close_s=close_s))
    )
    proc = processes.popen(
        [sys.executable, str(script)], stderr=subprocess.PIPE, text=True, cwd=str(tmp_path)
    )
    deadline = time.monotonic() + 30
    while not (tmp_path / "ready").exists():
        assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
        assert time.monotonic() < deadline, "the stand-in loop never started"
        time.sleep(0.05)
    return proc


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_runs_the_close_out_and_the_process_exits_with_the_stopped_code(
    tmp_path: Path, signum: signal.Signals
) -> None:
    proc = _loop(tmp_path, close_s=0.2)
    try:
        proc.send_signal(signum)
        _, err = proc.communicate(timeout=30)
    finally:
        proc.kill()
    assert proc.returncode == run_stopped.EXIT_STOPPED
    assert (tmp_path / "finished").read_text() == signum.name
    assert err.strip().splitlines()[-1] == "run: STOPPED - 4 trials journalled, 2 cut"


def test_a_second_signal_exits_at_once(tmp_path: Path) -> None:
    proc = _loop(tmp_path, close_s=60)
    try:
        proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + 30
        while not (tmp_path / "started").exists():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        began = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=30)
    finally:
        proc.kill()
    assert proc.returncode == run_stopped.EXIT_STOPPED
    assert time.monotonic() - began < 20 and not (tmp_path / "finished").exists()
    assert "second signal" in err


def test_handlers_are_installed_on_the_main_thread_only_and_put_back() -> None:
    before = {sig: signal.getsignal(sig) for sig in run_stopped.SIGNALS}
    stop = run_stopped.StopSignal()
    answered: list[bool] = []
    thread = threading.Thread(target=lambda: answered.append(stop.install(lambda name: 0)))
    thread.start()
    thread.join()
    assert answered == [False]
    assert stop.install(lambda name: 0) is True
    assert all(signal.getsignal(sig) != before[sig] for sig in run_stopped.SIGNALS)
    stop.restore()
    assert {sig: signal.getsignal(sig) for sig in run_stopped.SIGNALS} == before


# --- the close-out over the harness's own records ------------------------------------------------


def _stream_without_a_result(path: Path) -> None:
    message = {
        "id": "m1",
        "model": "model-one",
        "usage": {"input_tokens": 1000, "output_tokens": 200},
        "content": [{"type": "text", "text": "working"}],
    }
    path.write_text(json.dumps({"type": "assistant", "message": message}) + "\n", encoding="utf-8")


def test_the_close_out_journals_every_cut_trial_and_writes_the_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / abx_benchmark.RUN_META_NAME).write_text(json.dumps({"task": "t"}))
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    journal = Journal(run_dir, task)
    journal.append(_trial("a", 1))
    journal.append(_trial("b", 1))

    # In its gate: the session ended `ok` and was priced.
    gated = _trial("a", 2, bedrock_cost_usd=19.82, pricing_basis="result")
    gated.metrics = Metrics(wall_clock_s=3000.0)
    # The pipeline, in its fan-out: its session returns what it harvested once the stop is asked.
    piped = _trial("x", 2, layout="multirepo")
    # An agent arm whose session does not return in time: its stream on disk has no result event.
    stuck = _trial("b", 2)
    _stream_without_a_result(run_dir / "stream-b-2.jsonl")
    live = run_stopped.LiveTrials()
    for row in (gated, piped, stuck):
        live.start(row)
    live.session_ended(gated)

    def harvest_when_stopped() -> None:
        while not RUN_STOP.requested:
            time.sleep(0.01)
        piped.status, piped.reason = "error", "stopped by the harness: signal SIGTERM"
        piped.metrics = Metrics(wall_clock_s=1200.0, usage=Usage(by_role={"architect": {"n": 1}}))
        piped.bedrock_cost_usd = 23.72
        live.session_ended(piped)

    worker = threading.Thread(target=harvest_when_stopped)
    worker.start()
    removed: list[str] = []

    def remove(runtime: object, rd: object, **kw: object) -> list[str]:
        removed.append(str(runtime))
        return ["c1", "c2"]

    monkeypatch.setattr(run_stopped, "remove_containers", remove)
    rendered: list[Mapping[str, Sequence[Trial]]] = []

    def render(trials: Mapping[str, Sequence[Trial]]) -> str:
        rendered.append(trials)
        return "# the report\n"

    report = tmp_path / "REPORT.md"
    code = abx_benchmark.close_stopped_run(
        "SIGTERM",
        run_dir=run_dir,
        task=task,
        arms=("a", "b", "x"),
        journal=journal,
        model="model-one",
        runtime="docker",
        render=render,
        report_path=report,
        settle_s=1.0,
        live=live,
    )
    worker.join()

    assert code == run_stopped.EXIT_STOPPED and removed == ["docker"]
    assert RUN_STOP.requested and RUN_STOP.reason == "signal SIGTERM"
    rows = {
        (r["arm"], r["trial"]): r
        for r in map(json.loads, (run_dir / JOURNAL_NAME).read_text().splitlines())
    }
    assert [key for key, r in rows.items() if r["status"] == "stopped"] == [
        ("a", 2),
        ("b", 2),
        ("x", 2),
    ]
    a2, b2, x2 = rows[("a", 2)], rows[("b", 2)], rows[("x", 2)]
    # The finished session keeps its cost; the row says where it was cut and how the session ended.
    assert a2["bedrock_cost_usd"] == 19.82 and a2["scored"] is False
    assert (
        a2["reason"] == "stopped by SIGTERM before its gate finished (its session had ended `ok`)"
    )
    assert a2["artifacts"]["stopped_stage"] == "gate" and a2["artifacts"]["session_status"] == "ok"
    # The pipeline trial keeps the per-role harvest its stopped session returned.
    assert x2["bedrock_cost_usd"] == 23.72 and x2["metrics"]["usage"]["by_role"] == {
        "architect": {"n": 1}
    }
    assert (
        x2["artifacts"]["stopped_stage"] == "gate" and x2["artifacts"]["session_status"] == "error"
    )
    # The session that never returned is priced from its stream: an estimate, never a cost.
    assert b2["reason"] == "stopped by SIGTERM in its session"
    assert b2["artifacts"]["stopped_stage"] == "session"
    assert b2["bedrock_cost_usd"] is None and b2["pricing_basis"] == "stream_accumulation"
    assert b2["metrics"]["usage"]["output_tokens"] == 200

    meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text())
    stopped = meta["stopped"]
    assert stopped["signal"] == "SIGTERM" and stopped["journalled"] == 2 and stopped["cut"] == 3
    assert stopped["cut_trials"] == [
        {"arm": "a", "trial": 2, "stage": "gate"},
        {"arm": "b", "trial": 2, "stage": "session"},
        {"arm": "x", "trial": 2, "stage": "gate"},
    ]
    assert stopped["containers_removed"] == 2 and stopped["at"].endswith("Z")
    assert "sizes" in meta, "the run sizes are recorded on a stopped run too"
    # The report is over the journalled rows, the cut ones included.
    assert report.read_text() == "# the report\n"
    assert [len(rendered[0][arm]) for arm in ("a", "b", "x")] == [2, 2, 1]
    err = capsys.readouterr().err.strip().splitlines()
    assert err[-1] == f"{abx_benchmark.VERDICT_WORD}: STOPPED - 2 trials journalled, 3 cut"
    assert any(line.startswith("run sizes") for line in err)
    events = [
        json.loads(line) for line in (run_dir / "harness-activity.jsonl").read_text().splitlines()
    ]
    last = events[-1]
    assert last["step"] == "harness_exit" and last["data"]["exit"] == "6"
    assert last["data"]["verdict"] == "STOPPED - 2 trials journalled, 3 cut"
    # A late row of a cut trial is refused.
    assert live.finish("a", 2) is False


def test_a_report_that_cannot_be_rendered_does_not_cost_the_verdict_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    monkeypatch.setattr(run_stopped, "remove_containers", lambda *a, **k: [])

    def render(trials: Any) -> str:
        raise ValueError("no")

    code = abx_benchmark.close_stopped_run(
        "SIGINT",
        run_dir=run_dir,
        task=task,
        arms=("a",),
        journal=Journal(run_dir, task),
        model=None,
        runtime=None,
        render=render,
        report_path=tmp_path / "REPORT.md",
        settle_s=0.0,
        live=run_stopped.LiveTrials(),
    )
    assert code == 6
    assert capsys.readouterr().err.strip().splitlines()[-1] == (
        f"{abx_benchmark.VERDICT_WORD}: STOPPED - 0 trials journalled, 0 cut"
    )


# --- the harness's side ---------------------------------------------------------------------------


def test_stopped_is_a_status_a_resume_runs_again_and_a_later_row_supersedes(tmp_path: Path) -> None:
    assert abx_harness.STOPPED_STATUS == "stopped" == run_stopped.STOPPED_STATUS
    assert abx_harness.STOPPED_STATUS in abx_harness.TRIAL_STATUSES
    cut, ran = _trial("x", 2, "stopped"), _trial("a", 1)
    assert already_recorded([cut, ran]) == {("a", 1)}
    assert cut.scored is False
    for row in (ran, cut, _trial("x", 2, "ok")):
        abx_harness.append_journal(tmp_path, row)
    assert [(t.arm, t.trial, t.status) for t in load_journal(tmp_path)] == [
        ("a", 1, "ok"),
        ("x", 2, "ok"),
    ]
    # A stopped row nothing superseded is read as journalled.
    abx_harness.append_journal(tmp_path, _trial("b", 2, "stopped"))
    assert [t.status for t in load_journal(tmp_path)] == ["ok", "ok", "stopped"]


def test_a_stopped_run_fails_like_any_trial_that_did_not_end_ok() -> None:
    trials = {"a": [_trial("a", 1)], "x": [_trial("x", 1, "stopped")]}
    assert abx_benchmark.exit_code_for(("a", "x"), trials, {}) == abx_benchmark.EXIT_TRIAL_FAILED


def test_a_session_that_ends_after_the_signal_starts_no_gate() -> None:
    row = _trial("a", 1, "error")
    assert abx_harness._skip_gate_without_change(row, "diff --git a/x b/x\n") is False
    run_stopped.STOP.signal_name = "SIGTERM"
    assert abx_harness._skip_gate_without_change(row, "diff --git a/x b/x\n") is True
    assert row.score.gate_summary == run_stopped.GATE_SKIPPED_STOPPED
    assert row.score.recall_reason == "", "its diff is real: the recall stays measured"


def test_the_trial_bodies_register_with_the_live_trials_and_the_run_installs_the_handlers() -> None:
    import inspect

    for body in (abx_harness._mono_trial_phases, abx_harness._multirepo_trial_phases):
        src = inspect.getsource(body)
        assert src.index("run_stopped.LIVE.start(t)") < src.index(
            "run_stopped.LIVE.session_ended(t)"
        )
        assert src.index("run_stopped.LIVE.session_ended(t)") < src.index("yield t")
    run = inspect.getsource(abx_benchmark._run_task)
    assert run.index("run_stopped.STOP.install(") < run.index("outcomes = run_arms(")
    assert "run_stopped.STOP.restore()" in run and "run_stopped.LIVE.finish(" in run


def test_the_report_renders_a_stopped_row(tmp_path: Path) -> None:
    cut = _trial("x", 1, "stopped", reason="stopped by SIGTERM in its session")
    text = _report(tmp_path, a=_trial("a", 1), x=cut)
    assert "stopped" in text


def test_the_stopped_code_is_documented() -> None:
    assert "SIGTERM or SIGINT exits 6" in " ".join((abx_benchmark.__doc__ or "").split())
