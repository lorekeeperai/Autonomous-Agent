"""The facts dump of a run with several trials holds one block per arm and trial, and every
single-trial key names the trial it was read from.

Each block is read from its own trial's journal row, stream, diff and directory. A run with one
trial per arm keeps its single-trial shape.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts, run_record
from tests.harness.recorded_runs import run_dirs

TASK = "demo-task"
MODEL = "us.anthropic.claude-fable-5-2"


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _row(arm: str, trial: int, cost: float, wall: float) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "input_tokens": 10 * trial,
        "output_tokens": 100 * trial,
        "cache_read_tokens": 1000 * trial,
        "cache_creation_tokens": 500 * trial,
        "models": [{"model_id": MODEL}],
    }
    if arm == "x":
        usage["by_role"] = {
            "business": {
                "input_tokens": 7 * trial,
                "output_tokens": 70 * trial,
                "cache_read_tokens": 0,
                "cache_creation_tokens": 0,
            }
        }
    return {
        "task_id": TASK,
        "arm": arm,
        "trial": trial,
        "status": "ok",
        "bedrock_cost_usd": cost,
        "metrics": {"wall_clock_s": wall, "usage": usage},
        "score": {"recall": 0.5 * trial, "touched": [f"part-{trial}"], "overreach": []},
    }


def _stream(trial: int) -> list[dict[str, Any]]:
    usage = {
        "input_tokens": 10 * trial,
        "cache_read_input_tokens": 1000 * trial,
        "cache_creation_input_tokens": 500 * trial,
        "output_tokens": 100 * trial,
    }
    return [
        {"type": "system", "subtype": "init", "model": MODEL, "session_id": f"s-{trial}"},
        {
            "type": "assistant",
            "parent_tool_use_id": None,
            "timestamp": f"2026-11-12T10:0{trial}:00.000Z",
            "message": {
                "id": f"m-{trial}",
                "role": "assistant",
                "usage": usage,
                "content": [
                    {"type": "tool_use", "id": f"t-{trial}", "name": "Bash", "input": {"q": "x"}}
                ],
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "timestamp": f"2026-11-12T10:0{trial}:30.000Z",
            "duration_ms": 30_000 * trial,
            "duration_api_ms": 10_000 * trial,
            "num_turns": 1,
            "usage": usage,
        },
    ]


def _diff(*paths: str) -> str:
    return "".join(
        f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-a\n+b\n" for p in paths
    )


def _x_record(run_dir: Path, trial: int) -> Path:
    x_dir = run_dir / "aa-runs" / f"{TASK}-x-{trial}"
    x_dir.mkdir(parents=True)
    _jsonl(
        x_dir / "trace.jsonl",
        [{"node": "business", "phase": "start", "seq": 1, "marker": f"trial-{trial}"}],
    )
    (x_dir / "status.md").write_text(
        f"# Run status — `{x_dir.name}`\n\n**Delivery: complete**\n", encoding="utf-8"
    )
    (x_dir / "design.json").write_text(
        json.dumps({"stories": [{"id": f"S{trial}", "title": f"story of trial {trial}"}]}),
        encoding="utf-8",
    )
    return x_dir


def run_of(root: Path, trials: int) -> Path:
    """A run directory with `trials` trials of arms a, b and x, each trial's figures its own."""
    run_dir = root / "runs" / "demo-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run-meta.json").write_text(
        json.dumps({"task": TASK, "arms": ["a", "b", "x"], "toolchain": "node"}), encoding="utf-8"
    )
    rows: list[dict[str, Any]] = []
    for trial in range(1, trials + 1):
        for arm in ("a", "b"):
            rows.append(_row(arm, trial, cost=1.0 * trial, wall=30.0 * trial))
            _jsonl(run_dir / f"stream-{arm}-{trial}.jsonl", _stream(trial))
            (run_dir / f"diff-{arm}-{trial}.patch").write_text(
                _diff(*(f"part-{trial}/f{i}.txt" for i in range(trial))), encoding="utf-8"
            )
        rows.append(_row("x", trial, cost=10.0 * trial, wall=300.0 * trial))
        (run_dir / f"diff-x-{trial}.patch").write_text(
            _diff(f"part-{trial}/x.txt"), encoding="utf-8"
        )
        _x_record(run_dir, trial)
    _jsonl(run_dir / "trials.jsonl", rows)
    return run_dir


def _stable(facts: dict[str, Any]) -> str:
    """A dump as text without the one field that is the clock's."""
    facts = json.loads(json.dumps(facts, default=str))
    facts["run"].pop("collected_at", None)
    return json.dumps(facts, indent=1, sort_keys=False)


def test_the_trial_numbers_of_a_run_are_read_from_its_rows_and_files(tmp_path: Path) -> None:
    run_dir = run_of(tmp_path, 2)
    assert run_record.trial_numbers(run_dir) == {"a": [1, 2], "b": [1, 2], "x": [1, 2]}
    # A trial that left a stream and no row yet (a live run) is a trial all the same.
    _jsonl(run_dir / "stream-a-3.jsonl", _stream(3))
    assert run_record.trial_numbers(run_dir)["a"] == [1, 2, 3]
    assert run_record.trial_numbers(tmp_path / "nowhere") == {}


def test_a_two_trial_run_yields_one_block_per_arm_and_trial(tmp_path: Path) -> None:
    facts = flow_facts.collect(run_of(tmp_path, 2))
    assert facts["run"]["trials"] == {"a": 2, "b": 2, "x": 2}
    trials = facts["trials"]
    assert sorted(trials) == ["a", "b", "x"]
    for arm in ("a", "b", "x"):
        assert sorted(trials[arm]) == ["1", "2"]
        for number in (1, 2):
            block = trials[arm][str(number)]
            # Each block is that trial's own row, diff and stream.
            assert block["trial"] == number and block["arm"] == arm
            assert block["recall"] == 0.5 * number
            assert block["touched"] == [f"part-{number}"]
            assert block["wall_clock_s"] == (300.0 if arm == "x" else 30.0) * number
            assert all(path.startswith(f"part-{number}/") for path in block["diff_files"])
    for arm in ("a", "b"):
        for number in (1, 2):
            block = trials[arm][str(number)]
            assert block["stream"]["file"] == f"stream-{arm}-{number}.jsonl"
            assert len(block["diff_files"]) == number
            assert block["stream"]["timeline"][0]["id"] == f"t-{number}"


def test_the_pipeline_block_of_each_trial_is_read_from_that_trials_directory(
    tmp_path: Path,
) -> None:
    facts = flow_facts.collect(run_of(tmp_path, 2))
    for number in (1, 2):
        x = facts["trials"]["x"][str(number)]["x"]
        assert x["trial"] == number
        assert x["dir"] == f"aa-runs/{TASK}-x-{number}"
        assert [story["id"] for story in x["stories"]] == [f"S{number}"]
        # The priced role rows and the profile's wall are that trial's journal row's.
        assert x["role_usage"]["business"]["output_tokens"] == 70 * number
        assert x["profile"]["wall_s"] == 300.0 * number


def test_every_single_trial_key_is_the_last_trial_and_names_it(tmp_path: Path) -> None:
    facts = flow_facts.collect(run_of(tmp_path, 2))
    assert facts["run"]["x_dir"] == f"aa-runs/{TASK}-x-2"
    assert facts["x"]["trial"] == 2 and facts["x"] == facts["trials"]["x"]["2"]["x"]
    for arm in ("a", "b", "x"):
        assert facts["arms"][arm]["trial"] == 2
        own = {k: v for k, v in facts["trials"][arm]["2"].items() if k != "x"}
        assert facts["arms"][arm] == own
    # One trial, one record: the row, the stream and the diff of `arms.<arm>` are the same trial's.
    for arm in ("a", "b"):
        block = facts["arms"][arm]
        assert block["stream"]["file"] == f"stream-{arm}-2.jsonl"
        assert block["recall"] == 1.0 and len(block["diff_files"]) == 2


def test_an_agent_arms_profile_reads_its_cost_and_its_stream_from_one_trial(
    tmp_path: Path,
) -> None:
    facts = flow_facts.collect(run_of(tmp_path, 2))
    for number in (1, 2):
        profile = facts["trials"]["a"][str(number)]["profile"]
        # The turns' prompts add up to the row's counters only when both are the same trial's.
        assert profile["context_matches_usage"] is True
        assert profile["context_peak_tokens"] == 1510 * number
        assert profile["time"]["wall_s"] == 30.0 * number
        assert profile["cost_source"] == "trials.jsonl"
    assert facts["arms"]["a"]["profile"] == facts["trials"]["a"]["2"]["profile"]


def test_an_arm_whose_last_trial_left_no_row_is_read_from_its_last_journalled_trial(
    tmp_path: Path,
) -> None:
    run_dir = run_of(tmp_path, 2)
    _jsonl(run_dir / "stream-b-3.jsonl", _stream(3))
    facts = flow_facts.collect(run_dir)
    assert facts["run"]["trials"] == {"a": 2, "b": 3, "x": 2}
    assert facts["arms"]["b"]["trial"] == 2
    live = facts["trials"]["b"]["3"]
    assert live["trial"] == 3 and live["status"] is None
    assert live["stream"]["file"] == "stream-b-3.jsonl"


def test_a_one_trial_run_dumps_the_keys_it_always_had(tmp_path: Path) -> None:
    facts = flow_facts.collect(run_of(tmp_path, 1))
    assert "trials" not in facts and "trials" not in facts["run"]
    assert "trial" not in facts["x"]
    assert list(facts) == ["run", "meta", "arms", "x", "activity"]
    assert facts["run"]["x_dir"] == f"aa-runs/{TASK}-x-1"
    assert facts["arms"]["a"]["trial"] == 1


def test_a_pair_split_over_two_records_takes_an_arms_trials_with_the_arm(tmp_path: Path) -> None:
    primary = run_of(tmp_path / "one", 2)
    secondary = run_of(tmp_path / "two", 2)
    # The primary never ran arm x: no row, no diff, no record.
    rows = [json.loads(line) for line in (primary / "trials.jsonl").read_text().splitlines()]
    _jsonl(primary / "trials.jsonl", [row for row in rows if row["arm"] != "x"])
    for path in [*primary.glob("diff-x-*.patch"), *(primary / "aa-runs").iterdir()]:
        if path.is_dir():
            for inner in path.iterdir():
                inner.unlink()
            path.rmdir()
        else:
            path.unlink()
    facts = flow_facts.collect(primary, pair_with=secondary)
    assert facts["pair"]["arms_from_secondary"] == ["x"]
    assert sorted(facts["trials"]) == ["a", "b", "x"]
    assert facts["trials"]["x"]["2"]["x"] == facts["x"]


def _multi_trial(recorded: Path) -> bool:
    return any(len(found) > 1 for found in run_record.trial_numbers(recorded).values())


def test_three_recorded_one_trial_runs_dump_as_they_did(monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded run with one trial per arm goes through none of the per-trial assembly: every
    reader that takes a trial is called without one."""
    single = [r for r in reversed(run_dirs()) if not _multi_trial(r.path)]
    single = [r for r in single if (r.path / "trials.jsonl").is_file()][:3]
    if not single:
        pytest.skip("no recorded one-trial run in this checkout")
    asked: list[tuple[str, Any]] = []

    def recording(name: str) -> None:
        real = getattr(flow_facts, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            position = {"_arms": 1, "_x_dir": 2, "_x": 4}[name]
            asked.append(
                (name, kwargs.get("trial", args[position] if len(args) > position else None))
            )
            return real(*args, **kwargs)

        monkeypatch.setattr(flow_facts, name, wrapper)

    for name in ("_arms", "_x_dir", "_x"):
        recording(name)

    def never(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a one-trial run reached the per-trial assembly")

    monkeypatch.setattr(flow_facts, "_collect_trials", never)
    for recorded in single:
        facts = flow_facts.collect(recorded.path)
        assert "trials" not in facts and "trials" not in facts["run"], recorded.id
        assert "trial" not in (facts["x"] or {}), recorded.id
        assert list(facts) == ["run", "meta", "arms", "x", "activity"], recorded.id
    assert asked and all(trial is None for _name, trial in asked), asked


def test_a_recorded_multi_trial_run_dumps_one_consistent_block_per_trial() -> None:
    multi = [r for r in run_dirs() if _multi_trial(r.path)]
    multi = [r for r in multi if (r.path / "trials.jsonl").is_file()]
    if not multi:
        pytest.skip("no recorded multi-trial run in this checkout")
    for recorded in multi:
        facts = flow_facts.collect(recorded.path)
        numbers = run_record.trial_numbers(recorded.path)
        assert facts["run"]["trials"] == {arm: len(found) for arm, found in numbers.items()}
        for arm, found in numbers.items():
            assert sorted(facts["trials"][arm], key=int) == [str(n) for n in found], recorded.id
            for number in found:
                block = facts["trials"][arm][str(number)]
                assert block["trial"] == number
                stream = block.get("stream")
                if stream is not None:
                    assert stream["file"] == f"stream-{arm}-{number}.jsonl"
                if arm == "x" and block.get("x") is not None:
                    assert block["x"]["trial"] == number
                    assert block["x"]["dir"].endswith(f"-x-{number}")
            if arm in (facts["arms"] or {}):
                picked = facts["arms"][arm]["trial"]
                own = {k: v for k, v in facts["trials"][arm][str(picked)].items() if k != "x"}
                assert facts["arms"][arm] == own, recorded.id
        if facts["x"] is not None and "x" in (facts["arms"] or {}):
            assert facts["x"]["trial"] == facts["arms"]["x"]["trial"], recorded.id
            assert facts["run"]["x_dir"] == facts["x"]["dir"], recorded.id
