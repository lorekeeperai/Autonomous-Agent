"""`--defer-gates` - an arm's next trial does not wait for a gate.

With two or more trials per arm and without the option, each arm's worker runs trial n, then its
diff, gate and scoring, and only then trial n+1; the gates run one at a time, so a second trial
waits for the gate slot and for its own arm's gate. Under `--defer-gates` (default off; AgentCore
`harness.defer_gates`) the trial body is taken in two steps (`abx_harness.trial_phases`): the
session up to the captured diff on the arm's worker, then scoring, gate and teardown on the arm's
gate worker (`abx_orchestrator.DeferredGates`, first in first out), while the next trial's session
runs.

What these tests hold: with the option trial 2 starts before gate 1 ends and both trials are
journalled, each with its own gate, in trial order; without it the recorded order is serial and
the journal rows are the same; arm X's dollar ceiling is checked against the priced trial whose gate
has not finished (it waits for pricing, never for the gate); a harness error in a deferred gate is
the arm's error and the trials already paid for are still journalled; a cancelled worker abandons
what it has not started; the run record (`gates_deferred`, the deviation, the launch line) and the
activity events that still bracket every arm span and every gate span.

`abx_benchmark.main` is driven on a `tmp_path` runs root with every pre-spend probe faked and the
trial body a stand-in: no container, no network, no model.

.venv/bin/python -m pytest tests/harness/test_aa866_deferred_gates.py -q
"""

from __future__ import annotations

import inspect
import json
import threading
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    BUDGET_STOPPED_STATUS,
    DEFERRED_GATES_DEVIATION,
    Trial,
    TrialPhases,
    finish_trial,
    load_journal,
    trial_phases,
)
from autonomous_agent.harness.abx_orchestrator import DeferredGates
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.activity_log import read_events, spans
from autonomous_agent.harness.arm_run import (
    EXIT_HARNESS_ERROR,
    EXIT_OK,
    RUN_META_NAME,
    build_parser,
    defer_gates_decision,
)
from autonomous_agent.harness.arm_store_probe import StoreProbeVerdict
from autonomous_agent.harness.scoring import Score
from extensions.agentcore import schema as overrides_schema
from tests.harness.launch_support import SAMPLE_CORPUS, register_sample_task
from tests.harness.preflight_fakes import stub_pre_spend_probes

RUN_ID = "deferred"
WAIT_S = 20.0
#: Two million tokens each way price well above a $50 ceiling on the static table.
HEAVY_USAGE = Usage(input_tokens=2_000_000, output_tokens=2_000_000)

Mark = tuple[str, str, int]


class Body:
    """A stand-in trial body: a session, the one yield, a gate - each marked in the order it ran.

    `gate_hook(arm, trial)` runs inside the gate (a test blocks or fails one there); `started` and
    `gated` are the events the hooks wait on.
    """

    def __init__(
        self, *, usage: Usage | None = None, gate_hook: Callable[[str, int], None] | None = None
    ) -> None:
        self.marks: list[Mark] = []
        self.usage = usage
        self.gate_hook = gate_hook
        self.started: dict[tuple[str, int], threading.Event] = defaultdict(threading.Event)
        self.threads: dict[Mark, str] = {}
        self._lock = threading.Lock()

    def mark(self, what: str, arm: str, trial: int) -> None:
        with self._lock:
            self.marks.append((what, arm, trial))
            self.threads[(what, arm, trial)] = threading.current_thread().name

    def phases(self, task: Any, arm: str, trial: int, *args: Any, **kwargs: Any) -> TrialPhases:
        self.mark("session-start", arm, trial)
        self.started[(arm, trial)].set()
        row = Trial(
            task_id=task.id,
            arm=arm,
            trial=trial,
            status="ok",
            metrics=Metrics(wall_clock_s=0.01, usage=self.usage or Usage()),
        )
        self.mark("session-end", arm, trial)
        yield row
        self.mark("gate-start", arm, trial)
        if self.gate_hook is not None:
            self.gate_hook(arm, trial)
        row.score = Score(
            touched=list(task.expect_touched),
            expected=list(task.expect_touched),
            gate_ran=True,
            gate_summary=f"gate of {arm}-{trial}: 0 regressions",
        )
        self.mark("gate-end", arm, trial)
        return row

    def run_trial(self, *args: Any, **kwargs: Any) -> Trial:
        """What `run_trial` is without the option: the same body, both steps on the caller."""
        return finish_trial(self.phases(*args, **kwargs))

    def index(self, what: str, arm: str, trial: int) -> int:
        return self.marks.index((what, arm, trial))


def _drive(
    root: Path, monkeypatch: pytest.MonkeyPatch, body: Body, *extra: str, arms: str = "a"
) -> int:
    """`abx_benchmark.main` on `arms`, sequential, the runs root under `root`, the gate enabled (its
    baseline `{}`), the trial body `body` on both paths: `run_trial` without the option,
    `trial_phases` with it."""
    corpus_dir = root / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", root / "runs")
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    stub_pre_spend_probes(monkeypatch)
    task = register_sample_task(monkeypatch)
    verdict = StoreProbeVerdict(
        ok=True, identity="profile 'fixture'", tools=tuple(f"tool_{i}" for i in range(11))
    )
    monkeypatch.setattr(abx_benchmark, "store_preflight", lambda *a, **k: verdict)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", lambda *a, **k: {})
    monkeypatch.setattr(abx_benchmark, "run_trial", body.run_trial)
    monkeypatch.setattr(abx_benchmark, "trial_phases", body.phases)
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    return abx_benchmark.main(
        [
            "--tasks",
            task.id,
            "--corpus",
            SAMPLE_CORPUS.name,
            "--arm",
            arms,
            "--layout",
            "mono",
            "--no-sandbox",
            "--sequential",
            "--run-id",
            RUN_ID,
            "--report",
            str(root / "r.md"),
            *extra,
        ]
    )


def _rows(root: Path) -> list[dict[str, Any]]:
    lines = (root / "runs" / RUN_ID / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _meta(root: Path) -> dict[str, Any]:
    meta = json.loads((root / "runs" / RUN_ID / RUN_META_NAME).read_text(encoding="utf-8"))
    assert isinstance(meta, dict)
    return meta


# --- the option ---------------------------------------------------------------------------------


def test_the_option_is_off_by_default_and_in_the_overrides_schema() -> None:
    parser = build_parser()
    assert parser.parse_args([]).defer_gates is False
    assert parser.parse_args(["--defer-gates"]).defer_gates is True
    harness = overrides_schema.generate()["properties"]["harness"]["properties"]
    assert harness["defer_gates"] == {"type": "boolean", "default": False}
    committed = json.loads(
        (Path(overrides_schema.__file__).parent / "overrides.schema.json").read_text("utf-8")
    )
    assert committed["properties"]["harness"]["properties"]["defer_gates"]["default"] is False


def test_the_decision_is_on_only_with_a_second_trial_to_start() -> None:
    """Asked for with one trial per arm there is no next trial: the option is inert, said so, and
    not recorded as on. Not asked for it says nothing."""
    assert defer_gates_decision(False, 2) == (False, "")
    on, line = defer_gates_decision(True, 2)
    assert on is True and line.startswith("deferred gates: on") and "--defer-gates" in line
    inert, why = defer_gates_decision(True, 1)
    assert inert is False and why.startswith("deferred gates: off") and "one trial per arm" in why


def test_a_trial_body_driven_to_its_end_is_the_trial() -> None:
    """`finish_trial` takes both steps on the caller; a body that ends before its yield is finished
    by the first step; one that yields twice is refused. `trial_phases` is not itself a generator
    function: it picks the body, and its first step is the caller's to take."""
    body = Body()
    task = SimpleNamespace(id="t", expect_touched=["service-one"])
    row = finish_trial(body.phases(task, "a", 1))
    assert row.score.gate_summary == "gate of a-1: 0 regressions"
    assert [m[0] for m in body.marks] == ["session-start", "session-end", "gate-start", "gate-end"]

    def ends_early() -> TrialPhases:
        return Trial(task_id="t", arm="a", trial=1, status="error")
        yield  # pragma: no cover - makes this a generator

    assert finish_trial(ends_early()).status == "error"

    def twice() -> TrialPhases:
        row = Trial(task_id="t", arm="a", trial=1, status="ok")
        yield row
        yield row
        return row

    with pytest.raises(RuntimeError, match="yielded twice"):
        finish_trial(twice())
    assert not inspect.isgeneratorfunction(trial_phases)
    for name in ("_mono_trial_phases", "_multirepo_trial_phases"):
        function = getattr(abx_harness, name)
        assert inspect.isgeneratorfunction(function)
        source = inspect.getsource(function)
        assert source.count("yield t  # ") == 1, "one point between session and gate"
        assert source.index("yield t  # ") < source.index("t.score = score_diff(")
        assert source.index("record_bedrock_cost(t") < source.index("yield t  # ")


# --- the gate worker ----------------------------------------------------------------------------


def _trial(n: int) -> Trial:
    return Trial(task_id="t", arm="a", trial=n, status="ok")


def test_the_gate_worker_finishes_in_order_and_names_what_is_pending() -> None:
    gates = DeferredGates("a")
    release = threading.Event()
    done: list[int] = []
    one, two = _trial(1), _trial(2)

    def finish(n: int) -> Callable[[], None]:
        def run() -> None:
            assert release.wait(WAIT_S)
            done.append(n)

        return run

    gates.submit(one, finish(1))
    gates.submit(two, finish(2))
    assert gates.pending() == [one, two], "a trial is pending until its finish returned"
    release.set()
    gates.close()
    assert done == [1, 2] and gates.pending() == [] and gates.error is None
    gates.close()  # idempotent


def test_a_failed_finish_is_kept_and_the_later_ones_still_run() -> None:
    gates = DeferredGates("a")
    done: list[int] = []

    def fails() -> None:
        raise ValueError("gate bookkeeping broke")

    gates.submit(_trial(1), fails)
    gates.submit(_trial(2), lambda: done.append(2))
    gates.close()
    assert done == [2], "a paid trial behind a failed one is still finished"
    assert isinstance(gates.error, ValueError) and gates.pending() == []


def test_a_cancelled_worker_abandons_what_it_has_not_started() -> None:
    """The interrupt path: the finish that is running is joined, the queued ones are abandoned
    (their body closed), none of them finished."""
    gates = DeferredGates("a")
    running, release = threading.Event(), threading.Event()
    done: list[int] = []
    abandoned: list[int] = []

    def first() -> None:
        running.set()
        assert release.wait(WAIT_S)
        done.append(1)

    gates.submit(_trial(1), first)
    gates.submit(_trial(2), lambda: done.append(2), abandon=lambda: abandoned.append(2))
    assert running.wait(WAIT_S)
    closer = threading.Thread(target=lambda: gates.close(cancel=True))
    closer.start()
    release.set()
    closer.join(WAIT_S)
    assert not closer.is_alive(), "close joins the worker"
    assert done == [1] and abandoned == [2] and gates.pending() == []


# --- the trial loop -----------------------------------------------------------------------------


def test_with_the_option_trial_two_starts_before_gate_one_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    body = Body()
    late: list[str] = []

    def gate_one_waits_for_trial_two(arm: str, trial: int) -> None:
        if trial == 1 and not body.started[(arm, 2)].wait(WAIT_S):
            late.append("trial 2 did not start while gate 1 ran")

    body.gate_hook = gate_one_waits_for_trial_two
    code = _drive(tmp_path, monkeypatch, body, "--trials", "2", "--defer-gates")
    assert code == EXIT_OK and not late, late
    assert body.index("session-start", "a", 2) < body.index("gate-end", "a", 1)
    assert body.index("gate-end", "a", 1) < body.index("gate-start", "a", 2), "one gate worker"
    assert body.threads[("gate-start", "a", 1)] == "gate-a"
    assert body.threads[("session-start", "a", 2)] != "gate-a"
    rows = _rows(tmp_path)
    assert [(r["arm"], r["trial"]) for r in rows] == [
        ("a", 1),
        ("a", 2),
    ], "journalled once, in order"
    assert [r["score"]["gate_summary"] for r in rows] == [
        "gate of a-1: 0 regressions",
        "gate of a-2: 0 regressions",
    ]
    meta = _meta(tmp_path)
    assert meta["gates_deferred"] is True
    assert DEFERRED_GATES_DEVIATION in meta["deviations"]
    err = capsys.readouterr().err
    assert "deferred gates: on (--defer-gates" in err, err
    # The activity log still brackets every arm span and every gate span, each naming its trial.
    events = read_events(tmp_path / "runs" / RUN_ID)
    by_step: dict[str, list[Any]] = defaultdict(list)
    for span in spans(events):
        by_step[span.step].append(span)
    assert [s.kind for s in by_step["arm.a"]] == ["span", "span"]
    assert [s.data["trial"] for s in by_step["arm.a"]] == ["1", "2"]
    assert all(s.data["gate"] == "deferred" for s in by_step["arm.a"])
    assert [s.kind for s in by_step["gate.a"]] == ["span", "span"]
    assert [s.data["trial"] for s in by_step["gate.a"]] == ["1", "2"]
    assert all("queued_s" in s.data for s in by_step["gate.a"])
    assert [s.data["trial"] for s in by_step["score.a"]] == ["1", "2"]


def test_without_the_option_the_order_and_the_record_are_todays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    body = Body()
    code = _drive(tmp_path / "plain", monkeypatch, body, "--trials", "2")
    assert code == EXIT_OK
    assert body.marks == [
        (what, "a", trial)
        for trial in (1, 2)
        for what in ("session-start", "session-end", "gate-start", "gate-end")
    ]
    assert len(set(body.threads.values())) == 1, "everything on the arm's own worker"
    meta = _meta(tmp_path / "plain")
    assert meta["gates_deferred"] is False
    assert DEFERRED_GATES_DEVIATION not in meta["deviations"]
    assert "deferred gates" not in capsys.readouterr().err
    events = read_events(tmp_path / "plain" / "runs" / RUN_ID)
    arm_events = [e for e in events if e.step in ("arm.a", "gate.a", "score.a")]
    # A run of several trials names the trial on these events with or without the option;
    # the option's own fields (`queued_s`, the arm end's `gate: deferred`) stay the option's.
    own = ("queued_s", "gate")
    assert not any(
        key in (e.data or {}) for e in arm_events if e.step != "score.a" for key in own
    ), "no field of the option without it"
    assert {(e.data or {}).get("trial") for e in arm_events if e.phase != "start"} == {"1", "2"}
    # The same trial outcomes journal the same rows with the option.
    deferred = Body()
    assert (
        _drive(tmp_path / "deferred", monkeypatch, deferred, "--trials", "2", "--defer-gates") == 0
    )
    assert _rows(tmp_path / "plain") == _rows(tmp_path / "deferred")
    plain_results = json.loads(
        (tmp_path / "plain" / "runs" / RUN_ID / "trials.json").read_text(encoding="utf-8")
    )
    deferred_results = json.loads(
        (tmp_path / "deferred" / "runs" / RUN_ID / "trials.json").read_text(encoding="utf-8")
    )
    assert plain_results == deferred_results


def test_one_trial_per_arm_keeps_todays_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    body = Body()
    assert _drive(tmp_path, monkeypatch, body, "--defer-gates") == EXIT_OK
    assert len(set(body.threads.values())) == 1, "no gate worker: nothing to defer"
    meta = _meta(tmp_path)
    assert meta["gates_deferred"] is False and DEFERRED_GATES_DEVIATION not in meta["deviations"]
    assert "deferred gates: off" in capsys.readouterr().err


def test_the_ceiling_reads_the_priced_trial_whose_gate_has_not_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arm X's dollar ceiling waits for pricing, never for the gate: trial 1's gate is held until
    the ceiling has been asked about trial 2, and the ceiling still counts trial 1 - the second
    trial is a `budget_stopped` row, journalled after the first."""
    body = Body(usage=HEAVY_USAGE)
    asked = threading.Event()
    seen: list[list[tuple[str, int]]] = []
    real_stop = abx_benchmark.cost_ceiling_stop

    def recording_stop(ceiling: Any, trials: Any, arm: str) -> str:
        seen.append([(t.arm, t.trial) for t in trials])
        try:
            return real_stop(ceiling, trials, arm)
        finally:
            if len(seen) == 2:
                asked.set()

    late: list[str] = []

    def gate_waits_for_the_ceiling(arm: str, trial: int) -> None:
        if trial == 1 and not asked.wait(WAIT_S):
            late.append("the ceiling waited for the gate")

    body.gate_hook = gate_waits_for_the_ceiling
    monkeypatch.setattr(abx_benchmark, "cost_ceiling_stop", recording_stop)
    code = _drive(
        tmp_path,
        monkeypatch,
        body,
        "--trials",
        "2",
        "--defer-gates",
        "--arm-x-budget-usd",
        "50",
        "--arm-x-trial-budget-usd",
        "10",
        arms="x",
    )
    assert not late, late
    assert seen == [[], [("x", 1)]], "the pending trial, once, with its priced usage"
    rows = load_journal(tmp_path / "runs" / RUN_ID)
    assert [(t.trial, t.status) for t in rows] == [(1, "ok"), (2, BUDGET_STOPPED_STATUS)]
    assert rows[1].reason.startswith("arm-X cost ceiling reached")
    assert ("session-start", "x", 2) not in body.marks, "the prevented trial never started"
    assert code == EXIT_OK


def test_a_harness_error_in_a_deferred_gate_is_the_arms_error_and_loses_no_paid_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    body = Body()

    def gate_one_breaks(arm: str, trial: int) -> None:
        if trial == 1:
            assert body.started[(arm, 2)].wait(WAIT_S)
            raise OSError("the tree went away under the gate")

    body.gate_hook = gate_one_breaks
    code = _drive(tmp_path, monkeypatch, body, "--trials", "2", "--defer-gates")
    assert code == EXIT_HARNESS_ERROR
    err = capsys.readouterr().err
    assert "arm a: harness error OSError: the tree went away under the gate" in err, err
    rows = _rows(tmp_path)
    assert [(r["arm"], r["trial"]) for r in rows] == [("a", 2)], "trial 2 was paid for: journalled"
    assert all(t.name != "gate-a" for t in threading.enumerate()), "the gate worker was joined"
    events = read_events(tmp_path / "runs" / RUN_ID)
    failed = [e for e in events if e.step == "gate.a" and e.phase == "mark"]
    assert [(e.data or {}).get("status") for e in failed] == ["harness error"]
    assert (failed[0].data or {})["trial"] == "1"
