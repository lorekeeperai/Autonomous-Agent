"""The stopped-run close-out runs against the harness's own loop and a real container, and a cut
pipeline trial is priced from its directory.

A pipeline trial whose session does not return within the settle time is priced from the model
calls on disk.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import containers, processes
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import run_stopped, trace_harvest
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Usage
from autonomous_agent.harness.run_stop import RUN_STOP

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


# --- (a) a real signal to the harness's own loop --------------------------------------------------

#: `abx_benchmark.main` with its real scheduling, journal, handlers and close-out; only what
#: would spend or reach the box is replaced - the pre-spend probes and `run_trial`, whose
#: stand-in registers with the live trials exactly as the two real trial bodies do.
DRIVER = """
import json, os, sys, time
from datetime import date
from pathlib import Path
sys.path.insert(0, {repo!r})
import pytest
from autonomous_agent.harness import arm_container, bedrock_pricing, run_stopped
from autonomous_agent.harness import corpus as corpus_registry, task as task_registry
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_store_probe import StoreProbeVerdict
from autonomous_agent.harness.scoring import Score
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK
from tests.harness.preflight_fakes import stub_pre_spend_probes

root = Path({out!r})
os.environ["AA_MIN_FREE_DISK_GB"] = "0"
os.environ["AA_LOCAL_WORK_ROOT"] = str(root / "aa-work")
os.environ.pop("AA_ARM_CACHE_BASELINE", None)
patch = pytest.MonkeyPatch()
patch.setattr(bedrock_pricing, "CACHE_DIR", root / "pricing-cache")
patch.setattr(arm_container, "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL", date.max)
(root / "corpus" / ".git").mkdir(parents=True, exist_ok=True)
patch.setattr(abx_benchmark, "corpus_root", lambda corpus: root / "corpus")
patch.setattr(abx_benchmark, "RUNS_DIR", root / "runs")
patch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {{}})
stub_pre_spend_probes(patch)
patch.setitem(corpus_registry.REGISTRY, SAMPLE_CORPUS.name, SAMPLE_CORPUS)
patch.setitem(task_registry.TASKS, SAMPLE_TASK.id, SAMPLE_TASK)
verdict = StoreProbeVerdict(ok=True, identity="profile", tools=tuple(f"tool_{{i}}" for i in range(11)))
patch.setattr(abx_benchmark, "store_preflight", lambda *a, **k: verdict)
patch.setattr(abx_benchmark, "baseline_outcomes", lambda *a, **k: {{}})
# The session of the arm that never returns is given two seconds, not the run's 45.
patch.setattr(run_stopped, "SETTLE_S", 2.0)


def stand_in(task, arm, trial, run_dir, *args, **kwargs):
    row = Trial(task_id=task.id, arm=arm, trial=trial, status="ok")
    run_stopped.LIVE.start(row)
    if arm == "a":  # ends before the signal: journalled as any trial
        row.metrics = Metrics(wall_clock_s=0.1)
        row.score = Score(touched=[], expected=[], gate_ran=False, gate_summary="skipped")
        return row
    if arm == "b":  # in its session, a stream without a result event on disk; never returns
        message = {{
            "model": "model-one",
            "usage": {{"input_tokens": 10, "output_tokens": 20}},
            "content": [{{"type": "text", "text": "working"}}],
        }}
        (Path(run_dir) / "stream-b-1.jsonl").write_text(
            json.dumps({{"type": "assistant", "message": message}}) + "\\n", encoding="utf-8"
        )
        (root / "in-session").write_text("")
    else:  # the pipeline: its session ended and was priced, its gate never ends
        row.metrics = Metrics(wall_clock_s=1.5)
        row.bedrock_cost_usd = 1.25
        run_stopped.LIVE.session_ended(row)
        (root / "in-gate").write_text("")
    while True:
        time.sleep(0.05)


patch.setattr(abx_benchmark, "run_trial", stand_in)
code = abx_benchmark.main(
    ["--tasks", SAMPLE_TASK.id, "--corpus", SAMPLE_CORPUS.name,
     "--arm", "a+b+x", "--layout", "mono", "--no-sandbox", "--skip-maven",
     "--run-id", "stopped-run", "--report", str(root / "REPORT.md")]
)
print(f"main returned {{code}}", file=sys.stderr)
sys.exit(97)
"""


def _wait_for(proc: subprocess.Popen[str], ready: Any, what: str, within_s: float = 60) -> None:
    deadline = time.monotonic() + within_s
    while not ready():
        assert proc.poll() is None, f"the harness ended before {what} (exit {proc.returncode})"
        assert time.monotonic() < deadline, f"{what} never happened"
        time.sleep(0.05)


def test_a_sigterm_to_the_real_harness_loop_closes_the_run_out(tmp_path: Path) -> None:
    script = tmp_path / "driver.py"
    script.write_text(textwrap.dedent(DRIVER.format(repo=str(REPO), out=str(tmp_path))))
    log = tmp_path / "stderr.log"
    run_dir = tmp_path / "runs" / "stopped-run"
    journal = run_dir / "trials.jsonl"
    with log.open("w") as err:
        proc = processes.popen(
            [sys.executable, str(script)],
            stdout=subprocess.DEVNULL,
            stderr=err,
            text=True,
            cwd=str(tmp_path),
        )
        try:
            _wait_for(
                proc,
                lambda: (
                    (tmp_path / "in-session").exists()
                    and (tmp_path / "in-gate").exists()
                    and journal.exists()
                    and journal.read_text().strip()
                ),
                "one trial journalled and two live",
            )
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=45)
        finally:
            proc.kill()
            proc.wait()
    stderr = log.read_text()

    assert proc.returncode == run_stopped.EXIT_STOPPED, stderr[-2000:]
    # The driver's interpreter decides the word the lines open with; what follows it is pinned.
    said = [line.partition(": ")[2] for line in stderr.strip().splitlines()]
    assert said[-1] == "STOPPED - 1 trials journalled, 2 cut"
    assert "stopping - SIGTERM received" in said
    rows = {r["arm"]: r for r in map(json.loads, journal.read_text().splitlines())}
    assert {arm: r["status"] for arm, r in rows.items()} == {
        "a": "ok",
        "b": "stopped",
        "x": "stopped",
    }
    # The agent arm cut in its session: priced from its stream as an estimate.
    assert rows["b"]["artifacts"]["stopped_stage"] == "session"
    assert rows["b"]["reason"] == "stopped by SIGTERM in its session"
    assert rows["b"]["bedrock_cost_usd"] is None
    assert rows["b"]["metrics"]["usage"]["output_tokens"] == 20
    # The trial cut in its gate keeps what its finished session cost.
    assert rows["x"]["artifacts"]["stopped_stage"] == "gate"
    assert rows["x"]["artifacts"]["session_status"] == "ok"
    assert rows["x"]["bedrock_cost_usd"] == 1.25
    meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text())
    stopped = meta["stopped"]
    assert stopped["signal"] == "SIGTERM" and stopped["journalled"] == 1 and stopped["cut"] == 2
    assert stopped["cut_trials"] == [
        {"arm": "b", "trial": 1, "stage": "session"},
        {"arm": "x", "trial": 1, "stage": "gate"},
    ]
    assert "sizes" in meta, "the run sizes are measured on a stopped run too"
    events = [
        json.loads(line) for line in (run_dir / "harness-activity.jsonl").read_text().splitlines()
    ]
    last = events[-1]
    assert last["step"] == "harness_exit" and last["data"]["exit"] == "6"
    assert last["data"]["verdict"] == "STOPPED - 1 trials journalled, 2 cut"
    assert "stopped" in (tmp_path / "REPORT.md").read_text()


def test_the_settle_time_is_read_when_the_stop_runs() -> None:
    import inspect

    default = inspect.signature(abx_benchmark.close_stopped_run).parameters["settle_s"].default
    assert default is None, "a default bound at import cannot be shortened by a driver"
    assert run_stopped.SETTLE_S == 45.0


# --- (a) a real container -----------------------------------------------------------------------


#: The small image the container test starts.
HELPER_IMAGE = "busybox"


def _image_ready(runtime: str, runner: Any = subprocess.run) -> tuple[bool, bool]:
    """`(the helper image is here, this call pulled it)`: an image that
    was on the box before the test is not the test's to remove."""
    for pulled, argv in (
        (False, ["image", "inspect", HELPER_IMAGE]),
        (True, ["pull", "-q", HELPER_IMAGE]),
    ):
        try:
            done = runner([runtime, *argv], capture_output=True, text=True, timeout=40, check=False)
        except OSError, subprocess.TimeoutExpired:
            continue
        if done.returncode == 0:
            return True, pulled
    return False, False


def _remove_pulled_image(runtime: str, *, pulled: bool, runner: Any = subprocess.run) -> None:
    """Remove the helper image when this test pulled it, and only then. Never raises."""
    if not pulled:
        return
    with contextlib.suppress(Exception):
        runner([runtime, "rmi", HELPER_IMAGE], capture_output=True, timeout=60, check=False)


def _docker() -> tuple[str, bool]:
    """`(the runtime, whether the helper image was pulled for this test)`, or a skip."""
    runtime = shutil.which("docker")
    if not runtime:
        pytest.skip("docker is not on PATH")
    ready, pulled = _image_ready(runtime)
    if not ready:
        pytest.skip("the busybox image is not here and cannot be pulled")
    return runtime, pulled


def test_the_label_is_the_one_the_role_containers_carry() -> None:
    assert run_stopped.RUN_LABEL == containers.RUN_LABEL


def test_a_real_container_of_the_run_is_found_and_removed(tmp_path: Path) -> None:
    runtime, pulled = _docker()
    run_dir = tmp_path / "run"
    (run_dir / "wt-a-1").mkdir(parents=True)
    label = f"aa921-{uuid.uuid4().hex[:12]}-x-1"
    started: list[str] = []

    def start(*options: str) -> str:
        done = processes.run(
            [runtime, "run", "-d", "--rm", *options, HELPER_IMAGE, "sleep", "300"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if done.returncode != 0:
            pytest.skip(f"a container cannot be started here: {done.stderr.strip()[:200]}")
        started.append(done.stdout.strip())
        return started[-1]

    try:
        labelled = start("--label", f"{containers.RUN_LABEL}={label}")
        mounting = start("-v", f"{run_dir / 'wt-a-1'}:/w")
        foreign = start("--label", f"{containers.RUN_LABEL}=another-run-x-1")

        found = run_stopped.containers_of_run(runtime, run_dir, labels=[label])
        assert sorted(found) == sorted([labelled, mounting])
        assert run_stopped.containers_of_run(runtime, run_dir) == [mounting]

        removed = run_stopped.remove_containers(runtime, run_dir, labels=[label])
        assert sorted(removed) == sorted([labelled, mounting])
        running = processes.run(
            [runtime, "ps", "-q", "--no-trunc"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout.split()
        assert labelled not in running and mounting not in running
        assert foreign in running, "a container of another run is left alone"
    finally:
        if started:
            processes.run(
                [runtime, "rm", "-f", *started], capture_output=True, timeout=60, check=False
            )
        # The helper image goes with the test when the test brought it.
        _remove_pulled_image(runtime, pulled=pulled)


# --- (b) a cut pipeline trial is priced from its directory ---------------------------------------


def _call(role: str, container: str | None = None, **usage: int) -> str:
    event: dict[str, Any] = {"node": "model", "phase": "call", "role": role, "usage": usage}
    if container:
        event["container"] = container
    return json.dumps(event)


def _trial_dir(tmp_path: Path) -> Path:
    """A pipeline trial's directory as a stop leaves it: the run's own trace, into which the
    agents' events are merged as they arrive, and each agent's own trace."""
    trial_dir = tmp_path / "run" / "aa-runs" / "t-x-1"
    one = trial_dir / "agents" / "role-design-1"
    two = trial_dir / "agents" / "child-S-1-1"
    for directory in (one, two):
        directory.mkdir(parents=True)
    done = _call("design", input=2, output=100, cache_read=1000, cache_write=500)
    late = _call("design", input=1, output=50, cache_read=2000, cache_write=0)
    child = _call("developer[S-1]", input=4, output=10, cache_read=0, cache_write=300)
    (one / "trace.jsonl").write_text(f"{done}\n{late}\n")
    (two / "trace.jsonl").write_text(f"{child}\nnot json\n")
    merged = [
        _call("preflight", input=3, output=7, cache_read=0, cache_write=0),  # in-process
        _call(
            "design",
            "aa-t-x-1-role-design-1",
            input=2,
            output=100,
            cache_read=1000,
            cache_write=500,
        ),
        json.dumps({"node": "tool", "phase": "call", "usage": {"input": 999}}),
    ]
    (trial_dir / "trace.jsonl").write_text("\n".join(merged) + "\n")
    return trial_dir


def test_the_completed_model_calls_on_disk_are_summed_once_per_agent(tmp_path: Path) -> None:
    found = trace_harvest.harvest(_trial_dir(tmp_path))

    # The design agent's own trace is ahead of the merged one (2 calls against 1): it counts,
    # once. The child reached the merged trace not at all. The in-process call is only there.
    # The harvest also holds `by_model` and `in_flight` (own tests).
    assert found is not None
    assert {key: found[key] for key in found if key not in ("by_model", "in_flight")} == {
        "input_tokens": 10,
        "output_tokens": 167,
        "cache_read_tokens": 3000,
        "cache_creation_tokens": 800,
        "model_calls": 4,
        "agents": 3,
    }
    # A hosted run names the session after the agent: `<prefix>-<agent>-<session id>`.
    hosted = tmp_path / "hosted"
    (hosted / "agents" / "child-S-1-1").mkdir(parents=True)
    one = _call("developer[S-1]", input=1, output=2, cache_read=3, cache_write=4)
    (hosted / "agents" / "child-S-1-1" / "trace.jsonl").write_text(f"{one}\n")
    session = "part-child-S-1-1-0123456789abcdef0123456789abcdef"
    other = "part-child-S-1-10-0123456789abcdef0123456789abcdef"
    (hosted / "trace.jsonl").write_text(
        _call("developer[S-1]", session, input=1, output=2, cache_read=3, cache_write=4)
        + "\n"
        + _call("developer[S-10]", other, input=5, output=5, cache_read=5, cache_write=5)
        + "\n"
    )
    counted = trace_harvest.harvest(hosted)
    assert counted is not None and counted["model_calls"] == 2 and counted["output_tokens"] == 7
    assert trace_harvest.harvest(tmp_path / "nowhere") is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert trace_harvest.harvest(empty) is None


def test_a_pipeline_trial_cut_in_its_session_is_priced_from_its_directory(tmp_path: Path) -> None:
    _trial_dir(tmp_path)
    run_dir = tmp_path / "run"
    row = Trial(task_id="t", arm="x", trial=1, status="ok")
    entry = run_stopped.LiveTrial("x", 1, row, started_at=time.time() - 30)

    cut = abx_benchmark._stopped_row(entry, "SIGTERM", run_dir, "us.anthropic.claude-fable-5-2")

    assert cut.status == "stopped" and cut.artifacts["stopped_stage"] == "session"
    assert cut.pricing_basis == trace_harvest.PRICING_BASIS_TRACE == "trace_harvest"
    assert cut.bedrock_cost_usd is None, "an estimate is never journalled as a cost"
    assert cut.bedrock_cost_estimate_usd is not None and cut.bedrock_cost_estimate_usd > 0
    usage = cut.metrics.usage
    assert (usage.input_tokens, usage.output_tokens) == (10, 167)
    assert (usage.cache_read_tokens, usage.cache_creation_tokens) == (3000, 800)
    assert usage.partial is True and usage.token_source == "trace_harvest"
    assert cut.artifacts["trace_harvest"] == "4 model calls of 3 agents"
    assert cut.metrics.wall_clock_s >= 30
    # The figure is the four counters at the named model's card.
    priced = trace_harvest.estimate_usd(
        Usage(
            input_tokens=10, output_tokens=167, cache_read_tokens=3000, cache_creation_tokens=800
        ),
        "us.anthropic.claude-fable-5-2",
    )
    assert cut.bedrock_cost_estimate_usd == priced[0] and cut.pricing_source == priced[1]
    # The journal keeps it, and the report reads it as an estimate, in no quotient.
    again = Trial.from_dict(json.loads(json.dumps(cut.as_dict())))
    assert again.bedrock_cost_estimate_usd == cut.bedrock_cost_estimate_usd
    usd, how = abx_benchmark._bedrock_cost(again)
    assert usd is None and how.startswith("estimate: the trial's directory")
    assert abx_benchmark._cost_estimate(again) == cut.bedrock_cost_estimate_usd


def test_a_trial_with_nothing_on_disk_and_one_past_its_session_are_left_as_they_were(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bare = run_stopped.LiveTrial("x", 1, Trial(task_id="t", arm="x", trial=1, status="ok"))
    cut = abx_benchmark._stopped_row(bare, "SIGTERM", run_dir, "us.anthropic.claude-fable-5-2")
    assert cut.bedrock_cost_estimate_usd is None and cut.pricing_basis == ""
    assert "trace_harvest" not in cut.artifacts

    _trial_dir(tmp_path)
    priced = Trial(task_id="t", arm="x", trial=1, status="error", bedrock_cost_usd=23.72)
    gated = run_stopped.LiveTrial("x", 1, priced, stage=run_stopped.STAGE_GATE)
    kept = abx_benchmark._stopped_row(gated, "SIGTERM", run_dir, "us.anthropic.claude-fable-5-2")
    assert kept.bedrock_cost_usd == 23.72 and kept.bedrock_cost_estimate_usd is None
