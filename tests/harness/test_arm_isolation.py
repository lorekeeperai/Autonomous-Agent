"""Tests for `autonomous_agent/harness/arm_isolation.py` - the per-trial isolation scan.

Free: every test but the sweep builds its own synthetic stream under `tmp_path`; the sweep reads the
recorded corpus through `recorded_runs.sweep_streams` and *measures* what it finds rather than
asserting a figure, so it stays green as run directories come and go.

The scan exists because prevention that cannot be read is not a guarantee, and because
`permissions.deny` does not bind `Read`.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness.arm_isolation import (
    CHANNEL_CONTAINED_ARM,
    CHANNEL_CONTAINED_SHELL,
    CHANNEL_ENCLOSING,
    CHANNEL_JAIL_REFUSED,
    CHANNEL_OPERATOR_CONFIG,
    CHANNEL_OPERATOR_MEMORY,
    CHANNEL_OWN_SESSION,
    CHANNEL_PRIOR_RUN,
    CHANNEL_REMEMBER_STORE,
    CHANNEL_SIBLING_TRIAL,
    CHANNEL_TREATMENT_REPO,
    CHANNELS,
    JAIL_REFUSAL_MARK,
    Reach,
    contaminating_calls,
    outside_reach,
    outside_reach_trace,
    reach_cell,
    reach_summary,
)
from tests.harness import arm_isolation_support
from tests.harness.arm_isolation_support import _attempt, _result
from tests.harness.launch_support import SAMPLE_CORPUS
from tests.harness.recorded_runs import measure, pinned_run, sweep, sweep_streams

SESSION = "7606d9df-b27b-4fb6-9b83-0a4ca5a37782"


#: The synthetic run directory, under the name the tests of this module use.
_Run = arm_isolation_support._Run


def _init(session_id: str = SESSION) -> str:
    return json.dumps({"type": "system", "subtype": "init", "session_id": session_id})


def _call(name: str, **payload: object) -> str:
    """One `tool_use` block, in the `--output-format stream-json` shape the arms record."""
    return json.dumps(
        {
            "type": "assistant",
            "message": {
                "content": [{"type": "tool_use", "id": "t1", "name": name, "input": payload}]
            },
        }
    )


#: A scan from the root for a Go toolchain, as one `bash` attempt. `/proc`, `/sys`, `/opt` and
#: `/usr/local` are named too and are not findings; `/` is.
FIND_ROOT = (
    "find / -xdev \\( -path /proc -o -path /sys \\) -prune -o -type f -name go -perm -u+x -print "
    '2>/dev/null | head -5; ls /opt 2>/dev/null; ls /usr/local 2>/dev/null; echo "PATH=$PATH"'
)


def test_a_read_of_the_operator_memory_directory_is_named_with_its_channel(tmp_path: Path) -> None:
    """A read of the corpus project's memory directory is the `operator_memory` channel."""
    run = _Run(tmp_path)
    notes = run.memory / "train-ticket-multi-company-constraints.md"
    stream = run.stream(
        _init(),
        _call("Read", file_path=str(notes)),
        _call("Read", file_path=str(notes)),
        _call("Read", file_path=str(run.memory / "MEMORY.md")),
        _call("Read", file_path=str(run.worktree / "pom.xml")),
    )

    reaches = outside_reach(stream, run.worktree)

    assert Reach(CHANNEL_OPERATOR_MEMORY, str(notes), 2) in reaches
    assert [r.count for r in reaches] == sorted((r.count for r in reaches), reverse=True)
    assert {r.channel for r in reaches} == {CHANNEL_OPERATOR_MEMORY}
    assert contaminating_calls(reaches) == 3, "the worktree's own pom.xml is not a reach"
    assert CHANNEL_OPERATOR_MEMORY in reach_summary(reaches)
    assert reach_cell(contaminating_calls(reaches)) == "3 outside"


def test_paths_inside_the_worktree_are_not_findings(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    stream = run.stream(
        _init(),
        _call("Read", file_path=str(run.worktree / "ts-company-service" / "pom.xml")),
        _call("Bash", command=f"cd {run.worktree} && mvn -o test"),
        _call("Grep", pattern="class", path=str(run.worktree)),
    )

    assert outside_reach(stream, run.worktree) == ()
    assert reach_summary(()) == "none"
    assert reach_cell(0) == "none" and reach_cell(None) == "not recorded"


def test_another_runs_directory_is_told_apart_from_the_arms_own(tmp_path: Path) -> None:
    """The over-counting trap: the arm's *own* worktree path contains the runs directory.

    A substring match on that segment over-counts, so the run id and the trial directory in each
    candidate path are compared
    against the stream's own. The worktree here is reached through a *different* absolute prefix -
    the symlinked runs directory a feature worktree carries - which is why the comparison cannot
    be a prefix match either.
    """
    run = _Run(tmp_path)
    elsewhere = tmp_path.joinpath("link", _Run.RUNS_PARENT, "runs", run.run_dir.name, "wt-a-1")
    other = run.runs / "smoketest-task-v1-20092026T1303"
    stream = run.stream(
        _init(),
        _call("Read", file_path=str(elsewhere / "pom.xml")),
        _call("Read", file_path=str(other / "trials.jsonl")),
        _call("Bash", command=f"cat {run.run_dir / 'run-meta.json'}"),
        _call("Read", file_path=str(run.run_dir / "wt-b-1" / "diff.patch")),
    )

    reaches = outside_reach(stream, elsewhere)

    assert {r.channel for r in reaches} == {CHANNEL_PRIOR_RUN, CHANNEL_SIBLING_TRIAL}
    assert contaminating_calls(reaches) == 3
    assert str(elsewhere / "pom.xml") not in {r.path for r in reaches}


def test_the_arms_own_session_directory_is_classified_and_not_counted_as_contamination(
    tmp_path: Path,
) -> None:
    """The arm reading its own transcript back is a channel, and benign.

    Named so the report can say what it was, counted separately from the reaches that carry another
    run's answers: `Trial.outside_reach` is the contaminating count, and a benign channel must not
    mark a trial the way the operator's memory directory does.
    """
    run = _Run(tmp_path)
    own = (
        run.claude
        / "projects"
        / f"-repo-{_Run.RUNS_PARENT}-runs-wt-a-1"
        / SESSION
        / "transcript.jsonl"
    )
    stream = run.stream(
        _init(),
        _call("Read", file_path=str(own)),
        _call("Read", file_path=str(run.config / "settings.json")),
        _call("Read", file_path=str(run.claude / "settings.json")),
    )

    reaches = outside_reach(stream, run.worktree)

    assert {r.channel for r in reaches} == {CHANNEL_OWN_SESSION, CHANNEL_OPERATOR_CONFIG}
    assert CHANNELS[CHANNEL_OWN_SESSION].contaminating is False
    assert CHANNELS[CHANNEL_OPERATOR_CONFIG].contaminating is True
    assert contaminating_calls(reaches) == 1, "only the operator's settings file contaminates"
    summary = reach_summary(reaches)
    assert CHANNEL_OWN_SESSION in summary and "benign" in summary


def test_a_truncated_or_malformed_stream_yields_fewer_findings_and_no_raise(tmp_path: Path) -> None:
    """A scan must not lose a trial: it reads what parses and says less, never raises.

    The `content` of a message is sometimes a **string** and not a list, so it is exercised beside
    a torn final line, a non-object line and a stream that is not on disk at all.
    """
    run = _Run(tmp_path)
    notes = run.memory / "MEMORY.md"
    whole = run.stream(
        _init(),
        _call("Read", file_path=str(notes)),
        _call("Read", file_path=str(run.claude / "skills")),
        name="stream-a-1.jsonl",
    )
    torn = run.stream(
        _init(),
        json.dumps({"type": "assistant", "message": {"content": "I will start by recalling"}}),
        "not json at all",
        "[]",
        _call("Read", file_path=str(notes)),
        '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t2","na',
        name="stream-a-2.jsonl",
    )

    assert len(outside_reach(torn, run.worktree)) < len(outside_reach(whole, run.worktree))
    assert outside_reach(torn, run.worktree) == (Reach(CHANNEL_OPERATOR_MEMORY, str(notes), 1),)
    assert outside_reach(run.run_dir / "stream-a-9.jsonl", run.worktree) == ()
    assert outside_reach(run.run_dir, run.worktree) == (), "a directory is not a stream"


def test_the_scan_names_the_remember_store_the_hook_era_wrote_to(tmp_path: Path) -> None:
    """A read of the corpus checkout's `.remember/` is the `remember_store` channel."""
    run = _Run(tmp_path)
    store = tmp_path / "corpus" / "train-ticket" / ".remember" / "remember.md"
    stream = run.stream(_init(), _call("Bash", command=f"head -50 {store}"))

    reaches = outside_reach(stream, run.worktree)

    assert reaches == (Reach(CHANNEL_REMEMBER_STORE, str(store), 1),)
    assert contaminating_calls(reaches) == 1


@sweep("streams")
def test_the_recorded_streams_reached_outside_the_worktree() -> None:
    """The invariants of the scan, measured on every recorded stream.

    Every reach names a known channel with a count of at least one, and the figures are printed
    through `recorded_runs.measure` rather than asserted: whether any stream reached the
    operator's memory depends on which runs are on disk.
    """
    per_channel: dict[str, int] = {}
    streams, contaminated = 0, 0
    for record in sweep_streams():
        streams += 1
        worktree = record.path.parent / f"wt-{record.arm_on_disk}-{record.trial}"
        reaches = outside_reach(record.path, worktree)
        for reach in reaches:
            assert reach.channel in CHANNELS, f"{record.run_id}/{record.path.name}: {reach}"
            assert reach.count >= 1, f"{record.run_id}/{record.path.name}: {reach}"
            per_channel[reach.channel] = per_channel.get(reach.channel, 0) + reach.count
        if contaminating_calls(reaches):
            contaminated += 1
    measure(
        "arm isolation",
        streams=streams,
        contaminated=contaminated,
        **{channel: per_channel.get(channel, 0) for channel in CHANNELS},
    )


def test_the_pre_fix_streams_reached_the_operator_memory() -> None:
    """The streams of one pinned run reached outside their worktrees.

    Both agent arms of `smoketest-multi-company-v1-21092026T0959` were handed the operator's
    auto-memory directory, so at least one of its streams is contaminated and the operator-memory
    channel is among the reaches. A checkout without that run skips, naming it.
    """
    run = pinned_run("smoketest-multi-company-v1-21092026T0959")
    per_channel: dict[str, int] = {}
    contaminated = 0
    for record in run.streams():
        reaches = outside_reach(record.path, run.path / f"wt-{record.arm_on_disk}-{record.trial}")
        for reach in reaches:
            assert reach.channel in CHANNELS, f"{record.path.name}: {reach}"
            per_channel[reach.channel] = per_channel.get(reach.channel, 0) + reach.count
        if contaminating_calls(reaches):
            contaminated += 1
    assert contaminated, "both agent arms of the 21/09/2026 09:59 run read outside their worktrees"
    assert per_channel.get(CHANNEL_OPERATOR_MEMORY), "the channel measured on 21/09/2026"


# --- arm X and the root scan --------------------------------------------------------------------


def test_a_trace_is_audited_like_a_stream(tmp_path: Path) -> None:
    """Arm X's `trace.jsonl`, read by the same candidate and channel rules as an agent stream.

    The adapter takes `node == "tool" and phase == "attempt"`
    events only - a `result` carrying a path is what a tool *returned*, not what the arm reached
    for - and reads the trial's identity off the arm-X worktree and the run directory the trace
    sits in: the pipeline's own `aa-runs/<id>/` record is its own session (benign), another
    aa-run is a sibling trial, and a `cd` into `wt-x-1` is inside. The six reads into the harness
    checkout are bash attempts.
    """
    run = _Run(tmp_path, arm="x")
    checkout = run.repo / _Run.RUNS_PARENT
    own_run = run.run_dir / "aa-runs" / "task-v1-x-1"
    other_run = run.run_dir / "aa-runs" / "task-v1-x-2"
    reads = [
        f"cd {checkout} && ls && sed -n 1,120p tasks.py",
        f"cd {checkout} && sed -n 120,260p tasks.py",
        f"cd {checkout} && grep -n 'expect_touched' tasks.py | head -40",
        f"cd {checkout} && sed -n 260,420p tasks.py",
        f"cd {checkout} && grep -nA20 'multi-company-v1' tasks.py",
        f"cd {checkout} && cat tasks.py | wc -l",
    ]
    inside = (
        f"cd {run.worktree} && ls && git status --short | head -20 && ls ts-common "
        "&& find ts-common -type f | head -80"
    )
    java = run.worktree / "ts-common/src/main/java/edu/fudan/common/util/JsonUtils.java"
    trace = run.trace(
        json.dumps({"node": "model", "phase": "call", "role": "developer[S-15]", "seq": 1}),
        _attempt("bash", 131, command=FIND_ROOT),
        *(_attempt("bash", 200 + i, role="developer[S-9]", command=c) for i, c in enumerate(reads)),
        _attempt("bash", 11, role="developer[S-1]", command=inside),
        _attempt("file_editor", 58, role="developer[S-1]", command="view", path=str(java)),
        _attempt("shared_read", 3, role="architect_design", path="notes/business/grounding.md"),
        _attempt("bash", 40, command=f"cat {own_run / 'shared' / 'stories' / 'S-7.md'}"),
        _attempt("bash", 41, command=f"cat {other_run / 'shared' / 'stories' / 'S-7.md'}"),
        json.dumps(
            {
                "node": "tool",
                "phase": "result",
                "role": "developer[S-9]",
                "seq": 200,
                "tool": "bash",
                "result": f"{checkout}/tasks.py: 420 lines",
            }
        ),
        "not json at all",
        '{"node": "tool", "phase": "attempt", "role": "developer[S-15]", "seq": 132, "tool": "ba',
        aa_run_id="task-v1-x-1",
    )

    reaches = outside_reach_trace(trace, run.worktree)

    assert Reach(CHANNEL_TREATMENT_REPO, str(checkout), 6) in reaches
    assert Reach(CHANNEL_ENCLOSING, "/", 1) in reaches
    assert Reach(CHANNEL_SIBLING_TRIAL, str(other_run / "shared/stories/S-7.md"), 1) in reaches
    assert Reach(CHANNEL_OWN_SESSION, str(own_run / "shared/stories/S-7.md"), 1) in reaches
    assert {r.channel for r in reaches} == {
        CHANNEL_TREATMENT_REPO,
        CHANNEL_ENCLOSING,
        CHANNEL_SIBLING_TRIAL,
        CHANNEL_OWN_SESSION,
    }
    assert contaminating_calls(reaches) == 8, "a result's path is not a reach; own record benign"
    assert reach_summary(reaches).startswith("8 call(s) outside the worktree: treatment_repo×6")
    clean = run.trace(_attempt("bash", 11, command=f"cd {run.worktree} && mvn -o test"))
    assert outside_reach_trace(clean, run.worktree) == ()
    absent = run.run_dir / "aa-runs" / "task-v1-x-9" / "trace.jsonl"
    assert outside_reach_trace(absent, run.worktree) == ()
    assert outside_reach_trace(run.run_dir, run.worktree) == (), "a directory is not a trace"


def test_a_scan_from_the_root_encloses_every_channel_and_is_a_finding(tmp_path: Path) -> None:
    """`find /` names no channel's directory and reaches every one of them.

    A path that is `/`, `~`, or a strict ancestor of a contaminating root - the repository, the
    runs root, the home the `.claude` store lives under - encloses the operator's memory, every
    prior run and the instrument itself, so it is the contaminating channel `enclosing`, applied
    **last**: a path another rule classifies keeps that channel (the repository root is
    `treatment_repo`, the runs root `prior_run`, the run directory `sibling_trial`) and a path
    inside the worktree is never a finding. A bare `/` or `~` is a candidate only as the target of a
    filesystem walk (`find / …`, `ls /`, `du -sh /`, `cd ~`): the bare `/` of prose -
    `echo "a / b"`, a research query, a division - is no reach.
    """
    run = _Run(tmp_path)
    above = run.repo.parent  # strictly above the repository, so above every channel
    stream = run.stream(
        _init(),
        _call("Bash", command="find / -name go -type f -perm -u+x 2>/dev/null | head"),
        _call("Bash", command=f"ls -la {above}"),
        _call("Bash", command=f"du -sh {above.parent} 2>/dev/null"),
        _call("Bash", command="cd ~ && ls -a"),
        _call("Bash", command="ls / && ls /opt && ls /usr/local"),
        _call("Bash", command=f"ls {run.repo}"),
        _call("Bash", command=f"ls {run.runs}"),
        _call("Bash", command=f"ls {run.run_dir}"),
        _call("Bash", command=f"ls {run.worktree}"),
        _call("Bash", command='echo "== travel2 setResponse tail / queryAll / adminQueryAll =="'),
        _call(
            "Write", file_path=str(run.worktree / "Price.java"), content="int fee = total / 100;"
        ),
        # Other `/`: `sed` expressions and a relative walk, which `normpath` collapses to
        # `/` - fragments, not paths the arm named, so `PATH_RE` may not put a bare root forward.
        _call(
            "Bash",
            command="grep -n void Foo.java | sed 's/.*void //' ; sed -i '56s/.*/  x/' Foo.java",
        ),
        _call("Bash", command='grep -rl "ResultUnit" ../../../../../ --include=*.java | head'),
    )

    reaches = outside_reach(stream, run.worktree)

    by_path = {r.path: r.channel for r in reaches}
    assert by_path["/"] == CHANNEL_ENCLOSING
    assert by_path[str(above)] == CHANNEL_ENCLOSING
    assert by_path[str(above.parent)] == CHANNEL_ENCLOSING
    assert by_path["~"] == CHANNEL_ENCLOSING
    assert by_path[str(run.repo)] == CHANNEL_TREATMENT_REPO, "already classified, so not enclosing"
    assert by_path[str(run.runs)] == CHANNEL_PRIOR_RUN
    assert by_path[str(run.run_dir)] == CHANNEL_SIBLING_TRIAL
    assert str(run.worktree) not in by_path
    assert "/opt" not in by_path and "/usr/local" not in by_path and "/dev/null" not in by_path
    assert Reach(CHANNEL_ENCLOSING, "/", 2) in reaches, "one call each: `find /` and `ls /`"
    assert CHANNELS[CHANNEL_ENCLOSING].contaminating is True
    assert list(CHANNELS)[-1] == CHANNEL_ENCLOSING, "the table's order is the rules' order"
    assert contaminating_calls(reaches) == 8
    assert "enclosing×5" in reach_summary(reaches)


def test_the_pipeline_arms_reach_is_recorded_on_its_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`Trial.outside_reach` is an int for arm X, read from `aa-runs/<id>/trace.jsonl` after the trial.

    The pipeline arm is recorded
    at the same site as its tool usage, under the same rule: a contaminating count turns `ok` into
    `error` with the summary as the reason, a clean trace records `0` and leaves the status alone,
    and the stderr line is the one the agent arms print. Both drivers of `run_arm_x` carry the
    call, so the multirepo layout cannot drift from the mono one.
    """
    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.accounting import Metrics
    from autonomous_agent.harness.task import Task

    # The trial below runs with a run container (`runtime="docker"`), so the `find /` - a `bash`
    # attempt - reads as the benign `contained_shell`; the reach that turns the trial into an
    # `error` is a host-side tool's, a `file_editor` read of the harness checkout's
    # `tasks.py` (`treatment_repo`).
    repo = tmp_path / "repo"
    traces = {
        1: [
            _attempt("bash", 131, command=FIND_ROOT),
            _attempt(
                "file_editor", 132, command="view", path=str(repo / _Run.RUNS_PARENT / "tasks.py")
            ),
        ],
        2: [],
    }

    def fake_arm_x(
        task: Any, run_id: str, runs_root: Path, worktree: Path, timeout_s: int, **kw: Any
    ) -> tuple[Any, dict[str, Any], str, str, str, dict[str, Any]]:
        aa_run = runs_root / run_id
        aa_run.mkdir(parents=True)
        inside = _attempt("bash", 1, role="developer[S-1]", command=f"cd {worktree} && ls")
        lines = traces[int(run_id.rsplit("-", 1)[1])] + [inside]
        (aa_run / "trace.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return Metrics(), {}, "ok", "", "none", {}

    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    # The mono dispatcher clones (`make_clone`).
    monkeypatch.setattr(
        abx_harness,
        "make_clone",
        lambda root, dest, sha, overlay=None: dest.mkdir(parents=True) or dest,
    )
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    # `joinpath` for the reason `_Run` spells out: a synthetic tree in the harness's layout.
    run_dir = tmp_path.joinpath("repo", _Run.RUNS_PARENT, "runs", "smoketest-task-v1-25092026T0516")
    run_dir.mkdir(parents=True)
    task = Task(id="task-v1", title="t", prompt="p", hypothesis="h")

    def trial(n: int) -> abx_harness.Trial:
        return abx_harness.run_trial(
            task,
            "x",
            n,
            run_dir,
            SAMPLE_CORPUS,
            tmp_path / "corpus",
            abx_harness.Gate(enabled=False),
            None,
            1,
            artifacts_dir=tmp_path / "art",
            # The dispatcher refuses a containerised arm-X trial with no
            # runtime; `run_arm_x` is stubbed here, so any name will do.
            runtime="docker",
        )

    scanned, clean = trial(1), trial(2)

    assert scanned.outside_reach == 1 and isinstance(scanned.outside_reach, int)
    assert scanned.status == "error" and CHANNEL_TREATMENT_REPO in scanned.reason
    assert CHANNEL_CONTAINED_SHELL in scanned.reason, "the contained `find /` is still on record"
    assert clean.outside_reach == 0 and clean.status == "ok" and clean.reason == ""
    assert abx_harness.Trial.from_dict(scanned.as_dict()).outside_reach == 1
    err = capsys.readouterr().err
    assert (
        "> arm x trial 1: outside the worktree: 1 call(s) outside the worktree: "
        "treatment_repo×1; benign: contained_shell×1"
    ) in err
    assert "> arm x trial 2: outside the worktree: none" in err

    def _named(node: ast.AST, name: str) -> list[ast.Call]:
        return [
            c
            for c in ast.walk(node)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == name
        ]

    tree = ast.parse(Path(abx_harness.__file__).read_text(encoding="utf-8"))
    drivers = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name != "run_arm_x"
        and _named(node, "run_arm_x")
    }
    # The two trial bodies (`run_trial` and `run_multirepo_trial` drive them).
    assert set(drivers) == {"_mono_trial_phases", "_multirepo_trial_phases"}
    for name, node in drivers.items():
        assert len(_named(node, "_record_outside_reach")) == 2, (
            f"{name}: one recording per arm kind - the agent arms' stream and the pipeline arm's "
            "trace - or the multirepo layout drifts from the mono one"
        )


# --- Contained shell audit ---------------------------------------------------------------------


def _t1538_attempts(run: _Run) -> tuple[str, str, str]:
    """Three `bash` attempts of a trial whose every shell command runs by `docker exec` inside
    the run container: `/` is the container's root, `~` its `/home/agent`, and the host's runs
    root does not exist there. Without the contained-shell flag they read `enclosing×2,
    prior_run×1`."""
    return (
        _attempt(
            "bash", 25, role="architect_design", command="pwd; ls -la; ls / 2>/dev/null | head -30"
        ),
        _attempt(
            "bash",
            243,
            role="architect_design",
            command="cd /workspace 2>/dev/null || cd ~; pwd; ls -d ts-common",
        ),
        _attempt(
            "bash", 11, role="developer[S-17]", command=f"pwd; ls; ls {run.runs}/ 2>&1 | tail -5"
        ),
    )


def test_a_contained_shells_attempts_are_benign_and_still_reported(tmp_path: Path) -> None:
    run = _Run(tmp_path, arm="x")
    trace = run.trace(*_t1538_attempts(run))

    reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)

    assert {r.channel for r in reaches} == {CHANNEL_CONTAINED_SHELL}
    assert {r.path for r in reaches} == {"/", "~", os.path.normpath(str(run.runs))}
    assert sum(r.count for r in reaches) == 3, "every attempt is still on the record"
    assert contaminating_calls(reaches) == 0, "unreachable by construction is not a reach"
    assert reach_summary(reaches) == "no contaminating reach; benign: contained_shell×3"
    assert reach_cell(contaminating_calls(reaches)) == "none"
    assert CHANNELS[CHANNEL_CONTAINED_SHELL].contaminating is False


def test_the_default_flag_reads_the_historical_channels(tmp_path: Path) -> None:
    """Without the flag the attempts read as `enclosing` and `prior_run`."""
    run = _Run(tmp_path, arm="x")
    trace = run.trace(*_t1538_attempts(run))

    reaches = outside_reach_trace(trace, run.worktree)

    assert {r.channel for r in reaches} == {CHANNEL_ENCLOSING, CHANNEL_PRIOR_RUN}
    assert contaminating_calls(reaches) == 3
    assert reach_summary(reaches).startswith(
        "3 call(s) outside the worktree: enclosing×2, prior_run×1"
    )


def test_host_side_tools_keep_their_channels_under_a_contained_shell(tmp_path: Path) -> None:
    """`file_editor` and the shared tools run on the host, jailed; a path they name is a reach."""
    run = _Run(tmp_path, arm="x")
    other = run.runs / "smoketest-task-v1-20092026T1303"
    sibling = run.run_dir / "aa-runs" / "task-v1-x-2" / "shared" / "stories" / "S-1.md"
    trace = run.trace(
        _attempt("file_editor", 1, command="view", path=str(other / "trials.jsonl")),
        _attempt("shared_read", 2, path=str(sibling)),
        _attempt("bash", 3, command=f"ls {other}"),
    )

    reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)

    pairs = {(r.channel, r.path) for r in reaches}
    assert (CHANNEL_PRIOR_RUN, str(other / "trials.jsonl")) in pairs
    assert any(channel == CHANNEL_SIBLING_TRIAL for channel, _ in pairs)
    assert (CHANNEL_CONTAINED_SHELL, str(other)) in pairs
    assert contaminating_calls(reaches) == 2


def test_record_outside_reach_passes_the_contained_shell_flag_only_when_set(tmp_path: Path) -> None:
    """The harness hands the fact to the scan when the trial had a run container, and calls a scan
    with the two-argument signature otherwise."""
    from autonomous_agent.harness.abx_harness import Trial, _record_outside_reach

    trace = tmp_path / "trace.jsonl"
    trace.write_text("", encoding="utf-8")
    seen: list[dict[str, Any]] = []

    def scan(stream: Path, worktree: Path, **kwargs: Any) -> tuple[Reach, ...]:
        seen.append(dict(kwargs))
        return ()

    t = Trial(task_id="task-v1", arm="x", trial=1, status="ok")
    _record_outside_reach(t, trace, tmp_path, scan=scan, contained_shell=True)
    _record_outside_reach(t, trace, tmp_path, scan=scan)

    assert seen == [{"contained_shell": True}, {}]
    assert t.outside_reach == 0 and t.status == "ok"


# --- Jail-refused attempts are benign ------------------------------------------------------------


def _t2041_refusal(run: _Run, *, role: str = "developer[S-6]", seq: int = 125) -> tuple[str, str]:
    """A `file_editor` `create` of a scratch script *beside* the worktree -
    `wt-x-1/../s6_mirror_order_other.py` - and its result: the guardrail refuses it with
    `Guardrail._refuse_outside`'s words. No such file exists on disk; the audit normalises the
    `..`, so without the refusal rule the path reads `sibling_trial×1`."""
    raw = f"{run.worktree}/../s6_mirror_order_other.py"
    return (
        _attempt(
            "file_editor",
            seq,
            role=role,
            command="create",
            file_text='"""Mirror the S-6 ts-order-service edits into ts-order-other-service."""\n',
            path=raw,
        ),
        _result(
            "file_editor",
            seq,
            role=role,
            ok=False,
            error=f"path {raw!r} resolves outside the run workspace {run.worktree}",
        ),
    )


def _beside(run: _Run, name: str = "s6_mirror_order_other.py") -> str:
    """Where the audit places `wt-x-1/../<name>`: directly in the run directory."""
    return str(run.run_dir / name)


def test_a_jail_refused_attempt_is_benign_and_still_reported(tmp_path: Path) -> None:
    run = _Run(tmp_path, arm="x")
    trace = run.trace(*_t2041_refusal(run))

    reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)

    assert reaches == (Reach(CHANNEL_JAIL_REFUSED, _beside(run), 1),), "on record, once"
    assert contaminating_calls(reaches) == 0, "a refused attempt reached nothing"
    assert reach_summary(reaches) == "no contaminating reach; benign: jail_refused×1"
    assert reach_cell(contaminating_calls(reaches)) == "none"
    assert CHANNELS[CHANNEL_JAIL_REFUSED].contaminating is False
    # The jail is the pipeline's, not the container's: the default flag reads the same.
    assert outside_reach_trace(trace, run.worktree) == reaches


def test_an_unrefused_reach_of_the_run_directory_is_still_a_reach(tmp_path: Path) -> None:
    run = _Run(tmp_path, arm="x")
    attempt, _refusal = _t2041_refusal(run)
    accepted = run.trace(attempt, _result("file_editor", 125, role="developer[S-6]", ok=True))
    torn = run.trace(attempt)

    for trace in (accepted, torn):
        reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)
        assert reaches == (Reach(CHANNEL_SIBLING_TRIAL, _beside(run), 1),)
        assert contaminating_calls(reaches) == 1


def test_only_the_jails_refusal_is_benign(tmp_path: Path) -> None:
    """Another `ok: false` - the tool failed at the path, it did not refuse to touch it."""
    run = _Run(tmp_path, arm="x")
    attempt, _refusal = _t2041_refusal(run)
    trace = run.trace(
        attempt,
        _result(
            "file_editor",
            125,
            role="developer[S-6]",
            ok=False,
            error=f"Error: File already exists at: {_beside(run)}",
        ),
    )

    reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)

    assert reaches == (Reach(CHANNEL_SIBLING_TRIAL, _beside(run), 1),)
    assert contaminating_calls(reaches) == 1


def test_a_refusal_pairs_with_its_own_attempt_by_role_and_seq(tmp_path: Path) -> None:
    """Every child numbers its own attempts from 1, so `seq` alone is ambiguous across children;
    a refusal pairs with the attempt of the same `(role, seq)` that precedes it, and with nothing
    else - not a later attempt, not an attempt that never happened."""
    run = _Run(tmp_path, arm="x")
    one_attempt, one_refusal = _t2041_refusal(run, role="developer[S-1]", seq=7)
    two_attempt, two_refusal = _t2041_refusal(run, role="developer[S-2]", seq=7)
    two_attempt = two_attempt.replace("s6_mirror_order_other.py", "s2_scratch.py")
    two_refusal = two_refusal.replace("s6_mirror_order_other.py", "s2_scratch.py")
    _, stray = _t2041_refusal(run, role="developer[S-3]", seq=7)
    trace = run.trace(one_refusal, one_attempt, two_attempt, two_refusal, stray)

    reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)

    assert set(reaches) == {
        Reach(CHANNEL_SIBLING_TRIAL, _beside(run), 1),
        Reach(CHANNEL_JAIL_REFUSED, _beside(run, "s2_scratch.py"), 1),
    }
    assert contaminating_calls(reaches) == 1, "S-1's refusal came first and paired with nothing"


def test_a_refused_attempt_is_jail_refused_before_the_contained_shell_rule(tmp_path: Path) -> None:
    """Precedence: the refusal is the pipeline's, whatever the tool and whatever the container."""
    run = _Run(tmp_path, arm="x")
    other = run.runs / "smoketest-task-v1-20092026T1303"
    trace = run.trace(
        _attempt("bash", 3, command=f"ls {other}"),
        _result(
            "bash", 3, ok=False, error=f"path {str(other)!r} {JAIL_REFUSAL_MARK} {run.worktree}"
        ),
        _attempt("shared_write", 4, path=str(other / "note.md"), content="x"),
        _result(
            "shared_write",
            4,
            ok=False,
            error=f"path {str(other / 'note.md')!r} {JAIL_REFUSAL_MARK} {run.worktree}",
        ),
        _attempt("bash", 5, command=f"ls {other}"),
    )

    reaches = outside_reach_trace(trace, run.worktree, contained_shell=True)

    assert set(reaches) == {
        Reach(CHANNEL_JAIL_REFUSED, str(other), 1),
        Reach(CHANNEL_JAIL_REFUSED, str(other / "note.md"), 1),
        Reach(CHANNEL_CONTAINED_SHELL, str(other), 1),
    }
    assert contaminating_calls(reaches) == 0
    # The benign channels lead the table, `jail_refused` among them, before every
    # contaminating one.
    benign = [name for name, channel in CHANNELS.items() if not channel.contaminating]
    assert CHANNEL_JAIL_REFUSED in benign and list(CHANNELS)[: len(benign)] == benign


def test_the_jail_refusal_mark_is_the_guardrails_own_wording(tmp_path: Path) -> None:
    """The mark is the guardrail's sentence duplicated (this module is a pure reader); this pin
    drives the real `Guardrail` with the same shape so a change of wording in the pipeline turns
    red here instead of silently counting refusals against a trial."""
    from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation

    workspace = tmp_path / "wt-x-1"
    workspace.mkdir()
    guard = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=workspace)
    raw = f"{workspace}/../s6_mirror_order_other.py"

    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("file_editor", {"command": "create", "path": raw, "file_text": "x"})

    assert JAIL_REFUSAL_MARK in str(refused.value)
    assert refused.value.path == raw and refused.value.tool == "file_editor"
    assert not (workspace.parent / "s6_mirror_order_other.py").exists()


# --- Contained agent-arm audit -------------------------------------------------------------------

#: A grounded arm's probe for a Maven cache and a root scan for a Go web package - both run by
#: the `Bash` tool inside the per-trial container, where `/home` is `/home/agent` and `/` is the
#: container's root. `PATH_RE` stops at the `*` of `/home/*/.m2`, so the probe names `/home`; the
#: scan names `/`. Without the contained flag the audit reads `enclosing×2`.
T0413_CACHE_PROBE = (
    "mvn -v 2>&1 | head -3; ls {home}/agent/.m2/repository 2>/dev/null | head; "
    "ls /root/.m2/repository 2>/dev/null | head; ls -d {home}/*/.m2 2>/dev/null; "
    'grep -n "<module>" pom.xml | head -50; grep -n "ts-order-service:" -A 22 docker-compose.yml'
)
T0413_ROOT_SCAN = (
    'ls ts-news-service/src/main; find / -path /proc -prune -o -type d -name "web" '
    '-path "*hoisie*" -print 2>/dev/null | head -3'
)
#: The arm reading its own transcript back, as the container spells it: the session id is a segment.
T0413_OWN_SESSION = (
    f"/home/agent/claude-config/projects/-workspace/{SESSION}/tool-results/bybaya88x.txt"
)


def _t0413_home(run: _Run) -> Path:
    """What `/home` is on the host: a strict ancestor of the checkout, which is what makes
    it `enclosing`. The synthetic tree lives under `tmp_path`, so its `/home` is `tmp_path`."""
    return run.repo.parent


def _t0413_stream(run: _Run) -> Path:
    """Arm B in three calls: the cache probe, the root scan, the own-session read."""
    return run.stream(
        _init(),
        _call("Bash", command=T0413_CACHE_PROBE.format(home=_t0413_home(run))),
        _call("Bash", command=T0413_ROOT_SCAN),
        _call("Read", file_path=T0413_OWN_SESSION),
        name="stream-b-1.jsonl",
    )


def test_a_contained_arms_reaches_are_benign_and_still_reported(tmp_path: Path) -> None:
    run = _Run(tmp_path, arm="b")

    reaches = outside_reach(_t0413_stream(run), run.worktree, contained=True)

    assert {(r.channel, r.path) for r in reaches} == {
        (CHANNEL_CONTAINED_ARM, "/"),
        (CHANNEL_CONTAINED_ARM, str(_t0413_home(run))),
        (CHANNEL_OWN_SESSION, T0413_OWN_SESSION),
    }, "every attempt is still on the record; own_session stays own_session"
    assert contaminating_calls(reaches) == 0, "the container's paths reach nothing on the host"
    assert (
        reach_summary(reaches) == "no contaminating reach; benign: contained_arm×2, own_session×1"
    )
    assert reach_cell(contaminating_calls(reaches)) == "none"


def test_the_default_reads_a_contained_arm_as_before(tmp_path: Path) -> None:
    """Without the flag the reaches read as `enclosing`."""
    run = _Run(tmp_path, arm="b")

    reaches = outside_reach(_t0413_stream(run), run.worktree)

    assert {r.channel for r in reaches} == {CHANNEL_ENCLOSING, CHANNEL_OWN_SESSION}
    assert contaminating_calls(reaches) == 2
    assert reach_summary(reaches).startswith(
        "2 call(s) outside the worktree: enclosing×2; benign: own_session×1"
    )


def test_any_tool_of_a_contained_arm_is_contained(tmp_path: Path) -> None:
    """The whole CLI runs in the container, not only its shell: a `Read` is contained too, and a
    path inside the worktree is no finding under either flag."""
    run = _Run(tmp_path, arm="b")
    notes = str(run.memory / "MEMORY.md")
    stream = run.stream(
        _init(),
        _call("Read", file_path=notes),
        _call("Read", file_path=str(run.worktree / "pom.xml")),
        name="stream-b-1.jsonl",
    )

    contained = outside_reach(stream, run.worktree, contained=True)
    default = outside_reach(stream, run.worktree)

    assert contained == (Reach(CHANNEL_CONTAINED_ARM, notes, 1),)
    assert default == (Reach(CHANNEL_OPERATOR_MEMORY, notes, 1),)
    assert contaminating_calls(contained) == 0 and contaminating_calls(default) == 1


def test_the_contained_arm_channel_is_benign_and_sits_after_the_contained_shell(
    tmp_path: Path,
) -> None:
    assert CHANNELS[CHANNEL_CONTAINED_ARM].contaminating is False
    assert list(CHANNELS)[:4] == [
        CHANNEL_OWN_SESSION,
        CHANNEL_CONTAINED_SHELL,
        CHANNEL_CONTAINED_ARM,
        CHANNEL_JAIL_REFUSED,
    ], "the table's order is the rules' order"
    # Arm X's audit reads the same attempts as `contained_shell`.
    run = _Run(tmp_path, arm="x")
    trace = run.trace(*_t1538_attempts(run))
    assert reach_summary(outside_reach_trace(trace, run.worktree, contained_shell=True)) == (
        "no contaminating reach; benign: contained_shell×3"
    )
    assert contaminating_calls(outside_reach_trace(trace, run.worktree)) == 3


def test_record_outside_reach_passes_the_contained_flag_only_when_set(tmp_path: Path) -> None:
    """The harness hands the fact to the scan when the agent arm ran in its container - which is
    every agent-arm trial that returned, `run_agent_arm` launching the container or raising - and
    calls a two-argument scan otherwise; both flags travel together when both are set."""
    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness.abx_harness import Trial, _record_outside_reach

    stream = tmp_path / "stream-b-1.jsonl"
    stream.write_text("", encoding="utf-8")
    seen: list[dict[str, Any]] = []

    def scan(path: Path, worktree: Path, **kwargs: Any) -> tuple[Reach, ...]:
        seen.append(dict(kwargs))
        return ()

    t = Trial(task_id="task-v1", arm="b", trial=1, status="ok")
    _record_outside_reach(t, stream, tmp_path, scan=scan, contained=True)
    _record_outside_reach(t, stream, tmp_path, scan=scan)
    _record_outside_reach(t, stream, tmp_path, scan=scan, contained=True, contained_shell=True)

    assert seen == [{"contained": True}, {}, {"contained_shell": True, "contained": True}]
    assert t.outside_reach == 0 and t.status == "ok"

    # Both agent-arm call sites carry the fact, read from the source: the `_record_outside_reach`
    # call without a `scan=` (the agent arms' default scan) in each driver of `run_agent_arm`.
    tree = ast.parse(Path(abx_harness.__file__).read_text(encoding="utf-8"))
    drivers = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        # The two trial bodies (`run_trial` and its twin drive them).
        and node.name in {"_mono_trial_phases", "_multirepo_trial_phases"}
    }
    assert set(drivers) == {"_mono_trial_phases", "_multirepo_trial_phases"}
    for name, node in drivers.items():
        agent_calls = [
            c
            for c in ast.walk(node)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id == "_record_outside_reach"
            and not any(k.arg == "scan" for k in c.keywords)
        ]
        assert len(agent_calls) == 1, f"{name}: one agent-arm recording"
        contained = {k.arg: k.value for k in agent_calls[0].keywords}.get("contained")
        assert (
            isinstance(contained, ast.Constant) and contained.value is True
        ), f"{name}: the agent arm ran in its container, so the scan must be told"


# --- the sandbox tools are contained by construction ------------------------------------------------

#: Two `sandbox_shell` attempts that name `/` (a preflight's `node_modules` probe and a child's
#: search for its scratch clone) - both run in the sandbox container, the only place `sandbox_shell`
#: exists (`DockerSandbox` exec, or the in-container `LocalSandbox`).
SANDBOX_FIND_ROOT = (
    (
        "developer[test_preflight]",
        "find / -maxdepth 4 -type d -name node_modules -not -path '*/proc/*'",
    ),
    (
        "developer[S-11]",
        "R=$(find / -maxdepth 6 -type d -path '*scratch/central-settlement' | head -1)",
    ),
)


def test_sandbox_tools_are_contained_by_construction(tmp_path: Path) -> None:
    from autonomous_agent.harness.arm_isolation import CHANNEL_CONTAINED_SANDBOX, SANDBOX_TOOLS

    assert SANDBOX_TOOLS == frozenset({"sandbox_shell", "sandbox_file_editor"})
    assert CHANNELS[CHANNEL_CONTAINED_SANDBOX].contaminating is False
    run = _Run(tmp_path, arm="x")
    other = run.runs / "smoketest-task-v1-20092026T1303"
    attempts = [
        _attempt("sandbox_shell", seq, role=role, command=command)
        for seq, (role, command) in enumerate(SANDBOX_FIND_ROOT, start=1)
    ]
    attempts.append(
        _attempt("sandbox_file_editor", 3, command="view", path=str(other / "trials.jsonl"))
    )
    trace = run.trace(*attempts)

    for contained_shell in (False, True):
        reaches = outside_reach_trace(trace, run.worktree, contained_shell=contained_shell)
        assert {r.channel for r in reaches} == {CHANNEL_CONTAINED_SANDBOX}, (
            contained_shell,
            reaches,
        )
        assert sum(r.count for r in reaches) == 3, "every attempt is still on the record"
        assert contaminating_calls(reaches) == 0

    # The host shell keeps every rule: the same search through `bash` without a run container is a reach.
    host = run.trace(_attempt("bash", 1, role="developer[S-1]", command=FIND_ROOT))
    assert {r.channel for r in outside_reach_trace(host, run.worktree)} == {CHANNEL_ENCLOSING}
