"""Gate containers carry a processor and a memory limit when the operator sets one, a part whose
tests cannot run on the platform is reported ungated for every arm, and what gates in sequence
cost a run is on the record.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import (
    abx_harness,
    flow_facts,
    gate_slots,
    maven,
    node_gate,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)
from autonomous_agent.harness.abx_harness import Trial

# --- (a) the limits ------------------------------------------------------------------------------


def test_no_limit_is_set_unless_the_operator_sets_one() -> None:
    assert gate_slots.gate_container_limits({}) == []
    assert gate_slots.gate_limits_record({}) == {"cpus": None, "memory": None}
    assert gate_slots.gate_container_limits({"AA_GATE_CPUS": " ", "AA_GATE_MEMORY": ""}) == []


def test_the_limits_are_the_runtimes_own_options() -> None:
    env = {"AA_GATE_CPUS": "2.5", "AA_GATE_MEMORY": "6g"}
    assert gate_slots.gate_container_limits(env) == ["--cpus", "2.5", "--memory", "6g"]
    assert gate_slots.gate_limits_record(env) == {"cpus": "2.5", "memory": "6g"}
    assert gate_slots.gate_container_limits({"AA_GATE_MEMORY": "512M"}) == ["--memory", "512M"]
    assert gate_slots.gate_limits_line(env) == "gate limits: --cpus 2.5 --memory 6g"
    assert gate_slots.gate_limits_line({}) == ""


@pytest.mark.parametrize(
    "env",
    [
        {"AA_GATE_CPUS": "0"},
        {"AA_GATE_CPUS": "-1"},
        {"AA_GATE_CPUS": "two"},
        {"AA_GATE_MEMORY": "lots"},
        {"AA_GATE_MEMORY": "6 g"},
        {"AA_GATE_MEMORY": "0"},
    ],
)
def test_a_value_the_runtime_would_refuse_is_refused_naming_the_variable(
    env: dict[str, str],
) -> None:
    with pytest.raises(ValueError, match=next(iter(env))):
        gate_slots.gate_container_limits(env)


def test_the_many_part_gates_container_carries_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AA_GATE_CPUS", raising=False)
    monkeypatch.delenv("AA_GATE_MEMORY", raising=False)
    plain = node_gate._container_argv("docker", tmp_path, tmp_path / "cache", "true", name="n")
    assert "--cpus" not in plain and "--memory" not in plain
    monkeypatch.setenv("AA_GATE_CPUS", "2")
    monkeypatch.setenv("AA_GATE_MEMORY", "4g")
    limited = node_gate._container_argv("docker", tmp_path, tmp_path / "cache", "true", name="n")
    assert limited[:7] == ["docker", "run", "--rm", "--cpus", "2", "--memory", "4g"]
    # Nothing else of the argv moved.
    assert limited[:3] + limited[7:] == plain


def test_the_single_tree_gates_container_carries_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def run(cmd: list[str], **kw: Any) -> Any:
        seen.append(list(cmd))
        return processes.completed(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(maven.subprocess, "run", run)
    monkeypatch.delenv("AA_GATE_CPUS", raising=False)
    monkeypatch.delenv("AA_GATE_MEMORY", raising=False)
    maven._mvn(tmp_path, ("module-a",), tmp_path / "m2", 5, "docker")
    monkeypatch.setenv("AA_GATE_CPUS", "1.5")
    maven._mvn(tmp_path, ("module-a",), tmp_path / "m2", 5, "docker")
    plain, limited = seen
    assert "--cpus" not in plain
    assert limited[:5] == ["docker", "run", "--rm", "--cpus", "1.5"]
    assert limited[:3] + limited[5:] == plain
    # The orchestrator's own runner starts no container: nothing to limit.
    maven._mvn(tmp_path, ("module-a",), tmp_path / "m2", 5, maven.LOCAL_RUNTIME)
    assert "--cpus" not in seen[-1]


def test_the_launch_refuses_a_bad_limit_and_records_the_limits() -> None:
    src = inspect.getsource(abx_benchmark._run_task)
    assert src.index("gate_limits_record(") < src.index("outcomes = run_arms(")
    assert "gate limits: REFUSED" in src and '"gate_limits"' in src


# --- (b) ungated parts ----------------------------------------------------------------------------


def _by_service() -> dict[str, Any]:
    return {
        "part-one": {"built": "success", "regressions": []},
        "part-two": {
            "built": node_gate.BUILT_NOT_GATED,
            "failure_class": "unavailable",
            "baseline_failure_class": "unavailable",
        },
        "part-three": {"built": node_gate.BUILT_NOT_GATED, "failure_class": "network"},
        "part-four": {"built": node_gate.BUILT_NOT_GATED, "baseline_failure_class": "unavailable"},
        # Fails for the platform now but ran at the baseline: the arm's change, gated as such.
        "part-five": {"built": "failure", "failure_class": "unavailable"},
    }


def test_the_parts_whose_tests_cannot_run_on_the_platform_are_named() -> None:
    assert node_gate.ungated_rows(_by_service()) == ["part-four", "part-two"]
    assert node_gate.ungated_rows({}) == [] and node_gate.ungated_rows(None) == []
    assert "ungated_rows(" in inspect.getsource(abx_harness._apply_node_gate)


def _gated(arm: str, n: int, ungated: list[str] | None, wait_s: float = 0.0) -> Trial:
    trial = Trial(task_id="t", arm=arm, trial=n, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {"ran": True, "wait_s": wait_s, "width": 1}
    if ungated is not None:
        trial.score.detail["gate"]["ungated"] = ungated
    return trial


def test_the_report_lists_them_per_arm() -> None:
    rows = [
        _gated("a", 1, ["part-two"]),
        _gated("b", 1, []),
        _gated("x", 1, ["part-two", "part-four"]),
    ]
    text = "\n".join(abx_benchmark._per_trial_section(rows, ["a", "b", "x"]))
    assert (
        "> **Ungated parts** (tests that cannot run on this platform; no arm is judged on them): "
        "`a1` part-two · `x1` part-two, part-four"
    ) in text
    clean = "\n".join(abx_benchmark._per_trial_section([_gated("a", 1, [])], ["a"]))
    assert "Ungated parts" not in clean


def test_the_dump_lists_them_and_reads_a_recorded_row_too() -> None:
    listed = flow_facts._gate_facts({"ran": True, "ungated": ["part-two"]})
    assert listed is not None and listed["ungated"] == ["part-two"]
    # A row without the key: derived from its own rows by the same rule.
    derived = flow_facts._gate_facts({"ran": True, "by_service": _by_service()})
    assert derived is not None and derived["ungated"] == ["part-four", "part-two"]


# --- (c) what gates in sequence cost ---------------------------------------------------------------


def test_the_gate_wait_of_a_run() -> None:
    record = gate_slots.gate_wait_record(
        [
            ("a", 1, 0.0, 0.0),
            ("b", 1, 1199.368, 0.0),
            ("x", 1, 1945.753, 0.0),
            ("a", 2, 800.0, 74.263),
        ],
        width=1,
    )
    assert record == {
        "gate_wait_s": {"a-1": 0.0, "b-1": 1199.368, "x-1": 1945.753, "a-2": 874.263},
        "total_s": 4019.384,
        "gates": 4,
        "width": 1,
        "longest": "x-1",
    }
    assert gate_slots.gate_wait_line(record) == (
        "gate wait: 1:06:59 over 4 gates at width 1 (longest x-1 32:26)"
    )
    none = gate_slots.gate_wait_record([], width=2)
    assert none == {"gate_wait_s": {}, "total_s": 0.0, "gates": 0, "width": 2, "longest": None}
    assert gate_slots.gate_wait_line(none) == "gate wait: none (no gate ran)"


def test_a_rows_wait_is_its_slot_wait_and_its_queue_wait() -> None:
    row = _gated("a", 2, [], wait_s=800.0)
    row.score.detail["gate"]["queued_s"] = 74.263
    skipped = Trial(task_id="t", arm="x", trial=2, status="error")
    assert abx_benchmark.gate_waits([row, skipped]) == [("a", 2, 800.0, 74.263)]


def test_the_run_record_the_line_and_the_report_carry_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / abx_benchmark.RUN_META_NAME).write_text(json.dumps({"task": "t", "gate_width": 1}))
    rows = [_gated("a", 1, [], 0.0), _gated("x", 1, [], 1945.753)]
    record = abx_benchmark.record_gate_wait(tmp_path, rows)
    assert record is not None and record["total_s"] == 1945.753
    meta = json.loads((tmp_path / abx_benchmark.RUN_META_NAME).read_text())
    assert meta["gate_wait"] == record and meta["task"] == "t"
    assert capsys.readouterr().err.strip() == (
        "gate wait: 32:26 over 2 gates at width 1 (longest x-1 32:26)"
    )
    assert abx_benchmark.gate_wait_row(rows) == (
        "| gate wait | 32:26 over 2 gates at width 1 (longest x-1 32:26) — the time trials "
        "waited between their arm's end and their gate's start; `--gate-width` and "
        "`--defer-gates` are the operator's |"
    )
    run = inspect.getsource(abx_benchmark._run_task)
    assert "record_gate_wait(" in run
    assert "record_gate_wait(" in inspect.getsource(abx_benchmark.close_stopped_run)
    assert "gate_wait_row(" in inspect.getsource(abx_benchmark.render_report)


def test_the_dump_carries_it_from_the_record_or_from_the_rows(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    rows = [_gated("a", 1, [], 0.0), _gated("x", 1, [], 1945.753)]
    (run / "trials.jsonl").write_text("".join(json.dumps(t.as_dict()) + "\n" for t in rows))
    (run / "run-meta.json").write_text(json.dumps({"task": "t", "started_at": 1.0}))
    meta = flow_facts._meta(run)
    assert meta is not None
    assert meta["gate_wait"]["gate_wait_s"] == {"a-1": 0.0, "x-1": 1945.753}
    assert meta["gate_wait"]["total_s"] == 1945.753 and meta["gate_limits"] is None
    recorded = {
        "gate_wait_s": {"a-1": 1.0},
        "total_s": 1.0,
        "gates": 1,
        "width": 1,
        "longest": "a-1",
    }
    (run / "run-meta.json").write_text(
        json.dumps(
            {"task": "t", "gate_wait": recorded, "gate_limits": {"cpus": "2", "memory": None}}
        )
    )
    again = flow_facts._meta(run)
    assert again is not None and again["gate_wait"] == recorded
    assert again["gate_limits"] == {"cpus": "2", "memory": None}


def test_no_default_moved() -> None:
    assert gate_slots.DEFAULT_GATE_WIDTH == 1
    parser_src = inspect.getsource(abx_benchmark)
    assert 'dest="gate_width"' in parser_src and "--defer-gates" in parser_src
