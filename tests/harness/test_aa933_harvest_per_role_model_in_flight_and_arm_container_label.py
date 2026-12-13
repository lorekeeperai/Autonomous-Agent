"""A cut pipeline trial is priced per role at that role's model and says a call was in flight;
a stop finds an agent arm's container by the run label too.

Each agent's `role/settings` event names the model it ran with, and the harvest prices its calls
at that model; a call a stop cut in flight is recorded. An agent arm's container carries the run
label with the run directory's name as its value, and the stop asks for it beside the bind mount.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from autonomous_agent import containers
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import run_stopped, trace_harvest
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Usage, aggregate_cost_usd

ONE = "us.anthropic.claude-fable-5-2"
TWO = "us.anthropic.claude-sonnet-5"


def _event(node: str, phase: str, role: str, **more: Any) -> str:
    return json.dumps({"node": node, "phase": phase, "role": role, **more})


def _call(role: str, stop: str = "tool_use", **usage: int) -> str:
    return _event("model", "call", role, stop_reason=stop, usage=usage)


def _write(path: Path, *lines: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _trial_dir(tmp_path: Path) -> Path:
    trial_dir = tmp_path / "run" / "aa-runs" / "t-x-1"
    # The design role ran with model TWO and ended; the child with model ONE, cut while its
    # second call was out; a researcher was launched and cut before its first call returned.
    _write(
        trial_dir / "agents" / "role-design-1" / "trace.jsonl",
        _event("role", "settings", "design", model_id=TWO),
        _call("design", input=1000, output=2000, cache_read=0, cache_write=0),
        _event("tool", "attempt", "design"),
        _event("tool", "result", "design"),
        _call("design", "end_turn", input=1000, output=1000, cache_read=0, cache_write=0),
    )
    _write(
        trial_dir / "agents" / "child-S-1-1" / "trace.jsonl",
        _event("role", "settings", "developer[S-1]", model_id=ONE),
        _call("developer[S-1]", input=500, output=500, cache_read=0, cache_write=0),
        _event("tool", "attempt", "developer[S-1]"),
        _event("tool", "attempt", "developer[S-1]"),
        _event("tool", "result", "developer[S-1]"),
        _event("tool", "result", "developer[S-1]"),
    )
    _write(
        trial_dir / "agents" / "researcher-design-1-1" / "trace.jsonl",
        _event("role", "settings", "researcher[design]", model_id=ONE),
    )
    # An in-process role with no settings event: the run's model.
    _write(
        trial_dir / "trace.jsonl",
        _call("preflight", "end_turn", input=100, output=100, cache_read=0, cache_write=0),
    )
    return trial_dir


def test_each_call_is_counted_under_the_model_its_role_ran_with(tmp_path: Path) -> None:
    found = trace_harvest.harvest(_trial_dir(tmp_path))

    assert found is not None
    assert (found["model_calls"], found["agents"]) == (4, 3)
    assert (found["input_tokens"], found["output_tokens"]) == (2600, 3600)
    by_model = found["by_model"]
    assert {model: counts["model_calls"] for model, counts in by_model.items()} == {
        TWO: 2,
        ONE: 1,
        "": 1,
    }
    assert by_model[TWO]["output_tokens"] == 3000 and by_model[""]["input_tokens"] == 100
    # The per-model counters add up to the whole, counter for counter.
    for key in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens"):
        assert sum(counts[key] for counts in by_model.values()) == found[key]


def test_a_role_without_a_settings_event_takes_the_model_the_run_recorded_for_it(
    tmp_path: Path,
) -> None:
    trial_dir = tmp_path / "t"
    _write(
        trial_dir / "trace.jsonl",
        _call("design[detail 2]", "end_turn", input=1, output=1, cache_read=0, cache_write=0),
        _call("other", "end_turn", input=1, output=1, cache_read=0, cache_write=0),
    )
    found = trace_harvest.harvest(trial_dir, role_models={"design": TWO})
    assert found is not None and set(found["by_model"]) == {TWO, ""}

    meta = tmp_path / "run-meta.json"
    settings = {"design": {"model_id": TWO, "effort": "medium"}, "retry_backoff": {"initial_s": 4}}
    meta.write_text(json.dumps({"role_settings": settings}))
    assert trace_harvest.role_models_of(tmp_path) == {"design": TWO}
    assert trace_harvest.role_models_of(tmp_path / "nowhere") == {}


def test_the_estimate_is_the_sum_of_each_model_s_counters_at_its_own_card(tmp_path: Path) -> None:
    found = trace_harvest.harvest(_trial_dir(tmp_path))
    assert found is not None

    usd, source = trace_harvest.estimate_by_model_usd(found, ONE)

    expected = (
        aggregate_cost_usd(Usage(input_tokens=2000, output_tokens=3000), TWO)
        + aggregate_cost_usd(Usage(input_tokens=500, output_tokens=500), ONE)
        + aggregate_cost_usd(Usage(input_tokens=100, output_tokens=100), ONE)  # the run's model
    )
    assert usd == round(expected, 4)
    one_model = aggregate_cost_usd(Usage(input_tokens=2600, output_tokens=3600), ONE)
    assert usd != round(one_model, 4), "the design role's calls are not priced at the run's model"
    assert "static table" in source
    # A model with no card is not priced as another one: no figure at all.
    found["by_model"]["no-such-model"] = dict(found["by_model"][ONE])
    assert trace_harvest.estimate_by_model_usd(found, ONE)[0] is None
    # One model everywhere is the figure of the one-model estimate.
    counters = {"input_tokens": 10, "output_tokens": 167}
    plain: dict[str, Any] = {**counters, "by_model": {"": dict(counters)}}
    assert (
        trace_harvest.estimate_by_model_usd(plain, ONE)[0]
        == trace_harvest.estimate_usd(Usage(input_tokens=10, output_tokens=167), ONE)[0]
    )


def test_a_call_that_had_started_and_not_returned_is_counted_in_flight(tmp_path: Path) -> None:
    found = trace_harvest.harvest(_trial_dir(tmp_path))

    # The child's tools had all returned (its next call was out) and the researcher had been
    # launched and had no call yet; the design role had ended its turn; a tool still running
    # is a tool in flight, not a model call.
    assert found is not None and found["in_flight"] == 2
    running = tmp_path / "running"
    _write(
        running / "trace.jsonl",
        _call("design", input=1, output=1, cache_read=0, cache_write=0),
        _event("tool", "attempt", "design"),
    )
    held = trace_harvest.harvest(running)
    assert held is not None and held["in_flight"] == 0
    assert trace_harvest.harvest_note(found) == (
        "4 model calls of 3 agents; 2 calls in flight at the cut are in no trace: a floor"
    )
    assert trace_harvest.harvest_note(held) == "1 model calls of 1 agents"


def test_a_cut_pipeline_trial_s_row_is_priced_per_role_and_says_what_was_in_flight(
    tmp_path: Path,
) -> None:
    _trial_dir(tmp_path)
    run_dir = tmp_path / "run"
    entry = run_stopped.LiveTrial(
        "x", 1, Trial(task_id="t", arm="x", trial=1, status="ok"), started_at=time.time() - 30
    )

    cut = abx_benchmark._stopped_row(entry, "SIGTERM", run_dir, ONE)

    found = trace_harvest.harvest(run_dir / "aa-runs" / "t-x-1")
    assert found is not None
    assert cut.bedrock_cost_estimate_usd == trace_harvest.estimate_by_model_usd(found, ONE)[0]
    assert cut.bedrock_cost_usd is None and cut.pricing_basis == "trace_harvest"
    assert cut.artifacts["trace_harvest"].endswith(
        "2 calls in flight at the cut are in no trace: a floor"
    )
    assert cut.artifacts["trace_harvest_in_flight"] == "2"
    assert cut.metrics.usage.models_configured == sorted([ONE, TWO])
    assert cut.status == "stopped", "the row's status is the stop's, as before"


# --- (b) an agent arm's container is found by the run label ---------------------------------------


class _Runtime:
    """`docker ps` / `inspect` / `rm` over a fixed set of containers."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.removed: list[str] = []

    def __call__(self, argv: list[str], **_: Any) -> Any:
        class Done:
            returncode = 0
            stdout = ""

        done = Done()
        if argv[1] == "ps":
            done.stdout = "\n".join(r["Id"] for r in self.records)
        elif argv[1] == "inspect":
            done.stdout = json.dumps(self.records)
        elif argv[1] == "rm":
            self.removed = argv[3:]
        return done


def test_the_agent_arm_s_container_carries_the_run_label_with_the_run_directory_s_name() -> None:
    # The launch builds its argv with `run_id = run_dir.name`; the label rides on it.
    class NoMounts:
        def bind_args(self) -> list[str]:
            return []

        def host_paths(self) -> tuple[str, ...]:
            return ()

    argv = containers.container_run_argv(
        runtime="docker",
        image="image-one",
        name="aa-arm-one",
        run_id="run-one",
        mounts=NoMounts(),
        env={},
        command=["true"],
    )
    assert argv[argv.index("--label") + 1] == f"{run_stopped.RUN_LABEL}=run-one"
    harness = Path(abx_benchmark.__file__).with_name("abx_harness.py").read_text(encoding="utf-8")
    launch = harness.split("def run_agent_arm(", 1)[1].split("\ndef ", 1)[0]
    assert "    run_id = run_dir.name\n" in launch and "run_id=run_id," in launch


def test_a_stop_removes_a_container_labelled_with_the_run_s_own_name(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-one"
    run_dir.mkdir()
    runtime = _Runtime(
        [
            {"Id": "arm", "Config": {"Labels": {run_stopped.RUN_LABEL: "run-one"}}, "Mounts": []},
            {"Id": "role", "Config": {"Labels": {run_stopped.RUN_LABEL: "t-x-1"}}, "Mounts": []},
            {"Id": "other", "Config": {"Labels": {run_stopped.RUN_LABEL: "run-two"}}, "Mounts": []},
            {"Id": "bare", "Config": {"Labels": {}}, "Mounts": []},
        ]
    )

    assert run_stopped.containers_of_run("docker", run_dir, runner=runtime) == ["arm"]
    removed = run_stopped.remove_containers("docker", run_dir, labels=["t-x-1"], runner=runtime)
    assert removed == ["arm", "role"] and runtime.removed == ["arm", "role"]
