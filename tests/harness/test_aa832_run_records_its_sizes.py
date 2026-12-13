"""A run records the size of its directory, its arm trees and its arm caches at harness
exit, and the free-space margin can be derived from the recorded runs.

The walk is bounded: a budget in seconds, `partial: true` with the reason when it is hit, and a
tree that is not there reads zero with a reason. The margin setting and its default do not move:
the derived figure is information on the free-space line.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import disk_space, flow_facts

MB = 1024 * 1024


def _fill(directory: Path, files: int, size: int = MB) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(files):
        (directory / f"f{i}.bin").write_bytes(b"x" * size)


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "demo-run"
    _fill(run_dir / "wt-a-1" / "src", 2)
    _fill(run_dir / "cache-a-1" / "m2", 3)
    _fill(run_dir / "wt-x-1", 1)
    _fill(run_dir / "logs", 1)
    return run_dir


class _Clock:
    """A clock that advances `step` seconds every time it is read."""

    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_the_sizes_of_the_run_directory_the_trees_and_the_caches_are_measured(
    tmp_path: Path,
) -> None:
    run_dir = _run_dir(tmp_path)
    sizes = disk_space.run_sizes(run_dir, {}, ["a", "x"])
    assert sizes["trees"]["a"]["mb"] == pytest.approx(2.0, abs=0.2)
    assert sizes["trees"]["a"]["files"] == 2
    assert sizes["trees"]["a"]["paths"] == [str(run_dir / "wt-a-1")]
    assert sizes["caches"]["a"]["mb"] == pytest.approx(3.0, abs=0.2)
    assert sizes["trees"]["x"]["mb"] == pytest.approx(1.0, abs=0.2)
    # The run directory's figure is the whole directory: the trees and caches under it are in it.
    assert sizes["run_dir"]["mb"] == pytest.approx(7.0, abs=0.5)
    assert sizes["run_dir"]["files"] == 7
    assert sizes["total_mb"] == sizes["run_dir"]["mb"]
    assert sizes["partial"] is False and "partial" not in sizes["run_dir"]
    assert sizes["budget_s"] == disk_space.SIZE_WALK_BUDGET_S and sizes["seconds"] >= 0


def test_a_tree_that_is_not_there_reads_zero_with_a_reason(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    sizes = disk_space.run_sizes(run_dir, {}, ["a", "b", "x"])
    assert sizes["trees"]["b"]["mb"] == 0 and sizes["trees"]["b"]["files"] == 0
    assert "not there" in sizes["trees"]["b"]["reason"]
    assert sizes["caches"]["x"]["mb"] == 0 and "not there" in sizes["caches"]["x"]["reason"]
    assert "partial" not in sizes["trees"]["b"] and sizes["partial"] is False


def test_a_tree_recorded_outside_the_run_directory_is_added_to_the_total(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    outside = tmp_path / "work" / "demo-run" / "wt-x-2"
    _fill(outside, 4)
    sizes = disk_space.run_sizes(run_dir, {"x": str(outside)}, ["a", "x"])
    assert sizes["trees"]["x"]["paths"] == [str(outside), str(run_dir / "wt-x-1")]
    assert sizes["trees"]["x"]["mb"] == pytest.approx(5.0, abs=0.3)
    assert sizes["run_dir"]["mb"] == pytest.approx(7.0, abs=0.5)
    assert sizes["total_mb"] == pytest.approx(11.0, abs=0.7)


def test_a_walk_that_meets_its_time_budget_is_partial_with_the_reason(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "demo-run"
    for i in range(40):
        _fill(run_dir / "wt-a-1" / f"d{i}", 30, size=10)
    sizes = disk_space.run_sizes(run_dir, {}, ["a"], budget_s=5.0, clock=_Clock(1.0))
    tree = sizes["trees"]["a"]
    assert tree["partial"] is True and "time budget" in tree["reason"] and "5" in tree["reason"]
    assert 0 < tree["files"] < 1200
    assert sizes["partial"] is True
    # What was not walked at all says so too, and reads zero.
    assert sizes["run_dir"]["partial"] is True and "time budget" in sizes["run_dir"]["reason"]


def test_a_hard_link_is_counted_once_and_a_link_is_not_followed(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    _fill(tree, 1)
    (tree / "again.bin").hardlink_to(tree / "f0.bin")
    _fill(tmp_path / "elsewhere", 5)
    (tree / "link").symlink_to(tmp_path / "elsewhere")
    found = disk_space.tree_size(tree)
    assert found["mb"] == pytest.approx(1.0, abs=0.1) and "partial" not in found


def test_the_margin_is_derived_from_the_recorded_runs_when_any_exist(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    assert disk_space.suggested_margin(runs) is None
    (runs / "no-meta").mkdir(parents=True)
    (runs / "old").mkdir()
    (runs / "old" / "run-meta.json").write_text(json.dumps({"task": "demo"}))
    assert disk_space.suggested_margin(runs) is None

    def recorded(name: str, total_gb: float, arms: dict[str, tuple[float, float]]) -> None:
        (runs / name).mkdir()
        sizes: dict[str, Any] = {
            "total_mb": total_gb * 1024,
            "partial": name == "cut",
            "trees": {arm: {"mb": tree * 1024} for arm, (tree, _) in arms.items()},
            "caches": {arm: {"mb": cache * 1024} for arm, (_, cache) in arms.items()},
        }
        (runs / name / "run-meta.json").write_text(json.dumps({"sizes": sizes}))

    recorded("small", 3.0, {"a": (1.0, 0.5)})
    recorded("large", 30.0, {"a": (6.0, 3.0), "x": (8.0, 4.0)})
    recorded("cut", 2.0, {"a": (1.0, 0.0)})
    found = disk_space.suggested_margin(runs)
    # The largest run, plus one more copy of its largest arm (tree and cache): what a gate's copy
    # and its installs add while the arms' trees are still there.
    assert found == {
        "suggested_gb": 42.0,
        "runs": 3,
        "partial_runs": 1,
        "largest_run": "large",
        "largest_run_gb": 30.0,
        "largest_arm_gb": 12.0,
        # One arm copy per gate slot; these runs recorded no width, so the default, one.
        "gate_width": 1,
        "gate_copies": 1,
        "gate_copies_gb": 12.0,
    }


def test_the_free_space_line_reports_the_derived_margin_and_the_setting_stays(
    tmp_path: Path,
) -> None:
    usage = lambda path: SimpleNamespace(free=401 * 1024**3, total=500 * 1024**3)
    plain = disk_space.measure(tmp_path, {}, disk_usage=usage)
    assert "derived" not in plain.line() and "suggested_margin" not in plain.record()

    (tmp_path / "earlier").mkdir()
    sizes = {
        "total_mb": 10 * 1024,
        "partial": False,
        "trees": {"a": {"mb": 2 * 1024}},
        "caches": {"a": {"mb": 1024}},
    }
    (tmp_path / "earlier" / "run-meta.json").write_text(json.dumps({"sizes": sizes}))
    found = disk_space.measure(tmp_path, {}, disk_usage=usage)
    assert found.required_gb == disk_space.DEFAULT_MIN_FREE_DISK_GB == 40.0
    assert found.source == disk_space.DEFAULT_SOURCE and found.ok
    assert found.line().startswith(f"free disk: 401.0 GB of 500.0 GB at {tmp_path} (margin 40 GB, ")
    assert "margin derived from 1 recorded run: 13 GB" in found.line()
    assert "largest run 10 GB + its largest arm 3 GB" in found.line()
    assert found.record()["suggested_margin"]["suggested_gb"] == 13.0
    # Information only: free space under the derived figure refuses nothing.
    low = disk_space.measure(
        tmp_path,
        {"AA_MIN_FREE_DISK_GB": "1"},
        disk_usage=lambda path: SimpleNamespace(free=5 * 1024**3, total=500 * 1024**3),
    )
    assert low.ok and low.refusal() == ""


def test_the_harness_exit_writes_the_sizes_into_the_run_meta(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = _run_dir(tmp_path)
    meta_path = run_dir / abx_benchmark.RUN_META_NAME
    meta_path.write_text(json.dumps({"task": "demo", "worktrees": {"x": str(run_dir / "wt-x-1")}}))
    sizes = abx_benchmark.record_run_sizes(run_dir, ["a", "b", "x"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["task"] == "demo" and meta["sizes"] == sizes
    assert meta["sizes"]["trees"]["a"]["files"] == 2
    assert meta["sizes"]["trees"]["b"]["mb"] == 0 and "reason" in meta["sizes"]["trees"]["b"]
    assert meta["sizes"]["trees"]["x"]["paths"] == [str(run_dir / "wt-x-1")]
    err = capsys.readouterr().err
    assert "run sizes: " in err and "arm a tree" in err


def test_a_run_without_a_run_meta_gets_none_and_the_exit_does_not_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = _run_dir(tmp_path)
    assert abx_benchmark.record_run_sizes(run_dir, ["a"]) is None
    assert not (run_dir / abx_benchmark.RUN_META_NAME).exists()
    assert "sizes not recorded" in capsys.readouterr().err


def test_the_sizes_are_recorded_at_the_exit_before_the_report_is_rendered() -> None:
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    main = source[source.index("\ndef main(") :]
    assert main.index("record_run_sizes(run_dir, args.arm)") < main.index("_write_flow_document(")
    assert main.index("trials_from_outcomes(") < main.index("record_run_sizes(run_dir, args.arm)")


def test_the_dump_carries_the_sizes_and_says_when_a_run_recorded_none(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    meta_path = run_dir / abx_benchmark.RUN_META_NAME
    meta_path.write_text(json.dumps({"task": "demo"}))
    before = flow_facts._meta(run_dir)
    assert before is not None and set(before["sizes"]) == {"not_applicable"}
    sizes = abx_benchmark.record_run_sizes(run_dir, ["a"])
    after = flow_facts._meta(run_dir)
    assert sizes is not None and after is not None and after["sizes"] == sizes
