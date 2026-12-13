"""The size walk of a run reaches every arm's trees within its budget or says which it did not
reach, and an agent arm's profile keeps its model and tool time after a compaction.

(1) The walk at harness exit gives every tree and cache a share of what is left of its budget, the
budget grows with the trials (bounded), each `wt-<arm>-<n>` and cache is reported on its own, and a
path no walk reached is named and reads no figure instead of a zero.

(2) A compacted session's `model_s` and `tool_s` sit under `profile.time`, and the result event
carries both durations whatever the session did. What a compaction breaks is
`context_matches_usage`: the session's counters hold the compaction calls, which are no turn of
the stream. The profile says so and counts them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import disk_space, flow_facts, run_record
from tests.harness.recorded_runs import run_dirs

MODEL = "us.anthropic.claude-fable-5-2"
ARMS = ["a", "b", "x"]


def _fill(directory: Path, dirs: int, files: int) -> None:
    for d in range(dirs):
        (directory / f"d{d}").mkdir(parents=True, exist_ok=True)
        for f in range(files):
            (directory / f"d{d}" / f"f{f}.bin").write_bytes(b"x" * 10)


def _two_trial_run(tmp_path: Path, trials: int = 2, dirs: int = 20, files: int = 30) -> Path:
    """Every arm's tree is as large as the others': no arm is cheap to walk."""
    run_dir = tmp_path / "runs" / "demo-run"
    for arm in ARMS:
        for trial in range(1, trials + 1):
            _fill(run_dir / f"wt-{arm}-{trial}", dirs=dirs, files=files)
            _fill(run_dir / f"cache-{arm}-{trial}", dirs=1, files=3)
    _fill(run_dir / "logs", dirs=1, files=2)
    return run_dir


class _Clock:
    """A clock that advances `step` seconds every time it is read."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class _Stops:
    """A clock that stands still for `reads` readings, then jumps past any deadline."""

    def __init__(self, reads: int) -> None:
        self.left = reads

    def __call__(self) -> float:
        self.left -= 1
        return 0.0 if self.left >= 0 else 1e9


# --- (1) the size walk ---------------------------------------------------------------------------


def test_a_budget_too_short_for_the_whole_run_still_reaches_every_arm_and_trial(
    tmp_path: Path,
) -> None:
    run_dir = _two_trial_run(tmp_path, dirs=80, files=60)
    # A whole tree costs about twenty clock readings here, so 0.8 s at 0.01 s a reading is spent
    # inside the second arm's trees when the walks go arm by arm under one deadline.
    sizes = disk_space.run_sizes(run_dir, {}, ARMS, budget_s=0.8, clock=_Clock(0.01))
    assert sizes["partial"] is True
    for arm in ARMS:
        tree = sizes["trees"][arm]
        assert tree["files"] > 0 and tree["mb"] > 0, (arm, tree)
        assert tree["paths"] == [str(run_dir / f"wt-{arm}-{n}") for n in (1, 2)]
        # Each trial's tree is reported on its own, and each was reached.
        assert [walk["path"] for walk in tree["by_path"]] == tree["paths"]
        assert all(walk["files"] > 0 for walk in tree["by_path"]), (arm, tree["by_path"])
        cache = sizes["caches"][arm]
        assert [Path(walk["path"]).name for walk in cache["by_path"]] == [
            f"cache-{arm}-1",
            f"cache-{arm}-2",
        ]
        assert all(walk["files"] == 3 for walk in cache["by_path"]), (arm, cache)
    assert "not_reached" not in sizes
    # A walk its share cut says so: what it counted is a lower bound.
    cut = [w for arm in ARMS for w in sizes["trees"][arm]["by_path"] if w.get("partial")]
    assert cut and all("share" in w["reason"] and "0.8" in w["reason"] for w in cut)


def test_a_walk_within_its_budget_is_whole_and_reports_every_trial(tmp_path: Path) -> None:
    run_dir = _two_trial_run(tmp_path)
    sizes = disk_space.run_sizes(run_dir, {}, ARMS)
    assert sizes["partial"] is False and "not_reached" not in sizes
    for arm in ARMS:
        assert sizes["trees"][arm]["files"] == 2 * 600
        assert [walk["files"] for walk in sizes["trees"][arm]["by_path"]] == [600, 600]
        assert "partial" not in sizes["trees"][arm]
    assert sizes["run_dir"]["files"] == 6 * 600 + 6 * 3 + 2


def test_a_recorded_tree_spelled_another_way_is_walked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _two_trial_run(tmp_path)
    monkeypatch.chdir(run_dir.parent)
    recorded = {arm: str(run_dir / f"wt-{arm}-2") for arm in ARMS}
    sizes = disk_space.run_sizes(Path(run_dir.name), recorded, ARMS)
    for arm in ARMS:
        assert len(sizes["trees"][arm]["paths"]) == 2 and sizes["trees"][arm]["files"] == 1200
    assert sizes["budget_s"] == 2 * disk_space.SIZE_WALK_BUDGET_S


def test_the_budget_grows_with_the_trials_and_is_bounded(tmp_path: Path) -> None:
    one = tmp_path / "one" / "demo-run"
    _fill(one / "wt-a-1", dirs=1, files=1)
    assert disk_space.run_sizes(one, {}, ["a"])["budget_s"] == disk_space.SIZE_WALK_BUDGET_S
    two = _two_trial_run(tmp_path / "two")
    assert disk_space.run_sizes(two, {}, ARMS)["budget_s"] == 2 * disk_space.SIZE_WALK_BUDGET_S
    many = tmp_path / "many" / "demo-run"
    for trial in range(1, 8):
        _fill(many / f"wt-a-{trial}", dirs=1, files=1)
    assert disk_space.size_walk_budget(7) == disk_space.SIZE_WALK_BUDGET_MAX_S
    assert disk_space.run_sizes(many, {}, ["a"])["budget_s"] == disk_space.SIZE_WALK_BUDGET_MAX_S
    assert disk_space.SIZE_WALK_BUDGET_S < disk_space.SIZE_WALK_BUDGET_MAX_S <= 300
    # A budget the caller names is the budget.
    assert disk_space.run_sizes(two, {}, ARMS, budget_s=7.0)["budget_s"] == 7.0


def test_a_tree_no_walk_reached_is_named_and_reads_no_figure(tmp_path: Path) -> None:
    run_dir = _two_trial_run(tmp_path)
    # The clock passes the deadline after the first walks: the rest is never started.
    sizes = disk_space.run_sizes(run_dir, {}, ARMS, budget_s=60.0, clock=_Stops(12))
    assert sizes["partial"] is True
    missed = sizes["not_reached"]
    assert str(run_dir / "wt-x-2") in missed and str(run_dir / "cache-x-2") in missed
    tree = sizes["trees"]["x"]
    assert str(run_dir / "wt-x-2") in tree["not_reached"]
    assert "wt-x-2" in tree["reason"] and "not reached" in tree["reason"]
    unreached = [
        e for e in (*sizes["trees"].values(), *sizes["caches"].values()) if e["mb"] is None
    ]
    assert unreached, "the clock stopped the walk and still every entry reads a figure"
    for entry in unreached:
        # No figure, not a zero: a zero would read as an empty tree.
        assert entry["files"] is None and entry["partial"] is True
        assert entry["not_reached"] == entry["paths"]
    line = disk_space.sizes_line(sizes)
    assert "arm x tree not reached" in line and "not reached: " in line and "wt-x-2" in line
    # The margin derived from such a record reads the unreached figure as nothing.
    assert disk_space._mb(unreached[0]) == 0.0


def test_the_line_names_what_the_budget_cut(tmp_path: Path) -> None:
    run_dir = _two_trial_run(tmp_path, dirs=80, files=60)
    sizes = disk_space.run_sizes(run_dir, {}, ARMS, budget_s=0.8, clock=_Clock(0.01))
    line = disk_space.sizes_line(sizes)
    assert line.startswith("run sizes: ") and "; partial: " in line
    named = line.split("; partial: ", 1)[1]
    assert "wt-" in named and "time budget" in named


def test_the_recorded_two_trial_walk_would_have_reached_the_pipelines_trees() -> None:
    """Replay of the rule on a recorded size record: where a run's walk left an arm's trees
    unstarted, the budget that run would get today is larger than the one it had."""
    starved = []
    for recorded in run_dirs():
        sizes = run_record.read_run_record(recorded.path).get("sizes")
        if not isinstance(sizes, dict):
            continue
        entries = [*sizes.get("trees", {}).values(), *sizes.get("caches", {}).values()]
        if any("before this walk started" in str(e.get("reason")) for e in entries):
            trials = max(len(e.get("paths") or []) for e in sizes["trees"].values())
            starved.append((recorded.id, sizes["budget_s"], disk_space.size_walk_budget(trials)))
    if not starved:
        pytest.skip("no recorded run whose size walk left a tree unstarted")
    for run_id, had, now in starved:
        assert now > had, run_id


# --- (2) the profile of a compacted session ----------------------------------------------------


def _usage(uncached: int, read: int, written: int, output: int) -> dict[str, int]:
    return {
        "input_tokens": uncached,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": written,
        "output_tokens": output,
    }


def _assistant(message_id: str, usage: dict[str, int]) -> dict[str, Any]:
    return {
        "type": "assistant",
        "parent_tool_use_id": None,
        "message": {
            "id": message_id,
            "role": "assistant",
            "usage": usage,
            "content": [{"type": "text", "text": "ok"}],
        },
    }


def _compacted_stream(compactions: int = 1) -> list[dict[str, Any]]:
    boundary = {
        "type": "system",
        "subtype": "compact_boundary",
        "compact_metadata": {
            "trigger": "auto",
            "pre_tokens": 1500,
            "post_tokens": 300,
            "duration_ms": 20_000,
        },
    }
    return [
        {"type": "system", "subtype": "init", "model": MODEL, "session_id": "s-1"},
        _assistant("m1", _usage(10, 0, 1000, 50)),
        _assistant("m2", _usage(5, 1000, 500, 100)),
        *[boundary] * compactions,
        _assistant("m3", _usage(5, 200, 300, 20)),
        {
            "type": "result",
            "subtype": "success",
            "duration_ms": 100_000,
            "duration_api_ms": 60_000,
            "num_turns": 3,
            # The result event's own usage is the session's turns; the compaction's call is not
            # among them.
            "usage": _usage(20, 1200, 1800, 170),
        },
    ]


#: The journal row of the same session: its counters are the model's whole use, the compaction
#: call included (40 uncached, 1500 read, 10 written and 400 output tokens more than the turns).
ROW: dict[str, Any] = {
    "task_id": "synthetic-task",
    "arm": "b",
    "trial": 1,
    "status": "ok",
    "context_bound": 200_000,
    "metrics": {
        "wall_clock_s": 110.0,
        "usage": {
            "input_tokens": 60,
            "output_tokens": 570,
            "cache_read_tokens": 2700,
            "cache_creation_tokens": 1810,
            "models": [{"model_id": MODEL}],
        },
    },
}


def _profile(tmp_path: Path, stream: list[dict[str, Any]], row: dict[str, Any] | None) -> Any:
    path = tmp_path / "stream-b-1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in stream), encoding="utf-8")
    return flow_facts._agent_profile(path, row)


def test_a_compacted_stream_still_yields_model_and_tool_seconds(tmp_path: Path) -> None:
    profile = _profile(tmp_path, _compacted_stream(), ROW)
    assert profile["compactions"]["count"] == 1
    time = profile["time"]
    assert time["wall_s"] == 100.0 and time["model_s"] == 60.0 and time["tool_s"] == 40.0
    assert time["model_share"] == 0.6
    # The compaction's own seconds are named: they are model time, inside `model_s`.
    assert time["compaction_s"] == 20.0
    assert profile["compactions"]["seconds"] == 20.0
    assert profile["compactions"]["events"][0]["duration_ms"] == 20_000


def test_the_compaction_calls_are_counted_and_the_turns_still_add_up(tmp_path: Path) -> None:
    profile = _profile(tmp_path, _compacted_stream(), ROW)
    # The turns' prompts (1010 + 1505 + 505) are the result event's usage, whole; the row holds
    # 1550 prompt tokens more - the compaction call's.
    assert profile["context_matches_usage"] is True
    assert profile["context_usage_basis"] == flow_facts.COMPACTED_USAGE_BASIS
    assert profile["compactions"]["prompt_tokens"] == 1550
    assert profile["context_peak_tokens"] == 1505


def test_a_difference_no_compaction_explains_still_reads_false(tmp_path: Path) -> None:
    # The same counters without a compaction in the stream: nothing accounts for the difference.
    stream = [r for r in _compacted_stream() if r.get("subtype") != "compact_boundary"]
    profile = _profile(tmp_path, stream, ROW)
    assert profile["context_matches_usage"] is False
    assert "context_usage_basis" not in profile and "compaction_s" not in profile["time"]
    assert profile["compactions"] == {"count": 0, "events": []}
    # A compacted stream whose turns do not add up to its own result event either: false too.
    broken = _compacted_stream()
    broken[-1] = {**broken[-1], "usage": _usage(20, 1200, 1900, 170)}
    assert _profile(tmp_path, broken, ROW)["context_matches_usage"] is False


def test_a_session_that_never_compacted_profiles_as_it_did(tmp_path: Path) -> None:
    stream = [r for r in _compacted_stream() if r.get("subtype") != "compact_boundary"]
    row = json.loads(json.dumps(ROW))
    row["metrics"]["usage"].update(
        input_tokens=20, output_tokens=170, cache_read_tokens=1200, cache_creation_tokens=1800
    )
    profile = _profile(tmp_path, stream, row)
    assert profile["context_matches_usage"] is True
    assert profile["time"] == {"wall_s": 100.0, "model_s": 60.0, "tool_s": 40.0, "model_share": 0.6}
    assert profile["compactions"] == {"count": 0, "events": []}
    assert "context_usage_basis" not in profile


def test_every_recorded_compacted_session_yields_both_times() -> None:
    compacted = 0
    for recorded in run_dirs():
        for path in sorted(recorded.path.glob("stream-*-*.jsonl")):
            profile = flow_facts._agent_profile(path, None)
            if not isinstance(profile.get("compactions"), dict):
                continue
            if not profile["compactions"]["count"] or "not_applicable" in profile["time"]:
                continue  # never compacted, or cut before its result event (no durations at all)
            compacted += 1
            time = profile["time"]
            assert time["model_s"] is not None and time["tool_s"] is not None, path
            assert time["model_s"] + time["tool_s"] == pytest.approx(time["wall_s"], abs=0.2)
    if not compacted:
        pytest.skip("no recorded stream of a compacted session that reached its result event")
