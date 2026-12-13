"""A launch checks its disk, and a gate row that failed for lack of space is not a regression.

A disk that fills during an arm's gate fails installs with a no-space error and leaves rows with
nothing to read, whose every baseline id would count as a regression:

* the local launch measures the free space of the runs root and refuses under a stated margin
  (``AA_MIN_FREE_DISK_GB``, default ``DEFAULT_MIN_FREE_DISK_GB``), prints the figures and records
  them in ``run-meta.json`` (``free_disk``); a dry run rehearses the refusal;
* a gate row whose failure text is a no-space error is classed ``no_space`` - infrastructure, not
  the arm's code: ``unmeasured``, no baseline asked, no regression counted, the gate summary ends
  ``; <k> not measured - no space`` and the benchmark's verdict line says so.

Hermetic.
"""

from __future__ import annotations

import errno
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import disk_space, maven, node_gate
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.maven import (
    LOCAL_RUNTIME,
    NO_SPACE,
    GateResult,
    out_of_space,
    run_gate,
)
from autonomous_agent.harness.node_gate import (
    FAILURE_CLASSES,
    BaselineUnusable,
    RepoRun,
    baseline_cache_path,
    baseline_outcomes_node,
    classify_failure,
)
from tests.harness.gate_rows_support import canned, exit_id, tap
from tests.harness.test_arm_canary import _drive
from tests.harness.test_maven import _POM_WITH_NAME, _fake_build, _write_pom
from tests.harness.test_node_gate_gate import _corpus_repo

GB = 1024**3

# --- (a) the free-space preflight -----------------------------------------------------------------


def _usage(free_gb: float, total_gb: float = 500.0) -> Any:
    return lambda path: SimpleNamespace(
        total=int(total_gb * GB), used=int((total_gb - free_gb) * GB), free=int(free_gb * GB)
    )


def test_the_margin_is_a_setting_with_a_default() -> None:
    assert disk_space.min_free_gb({}) == (disk_space.DEFAULT_MIN_FREE_DISK_GB, "default")
    assert (
        disk_space.DEFAULT_MIN_FREE_DISK_GB >= 30
    ), "a many-repository run directory reached 30 GB"
    assert disk_space.min_free_gb({"AA_MIN_FREE_DISK_GB": "12.5"}) == (12.5, "AA_MIN_FREE_DISK_GB")
    assert disk_space.min_free_gb({"AA_MIN_FREE_DISK_GB": "0"}) == (0.0, "AA_MIN_FREE_DISK_GB")


@pytest.mark.parametrize("raw", ["plenty", "-1", "", "nan", "inf"])
def test_a_margin_that_is_not_a_figure_is_refused_by_name(raw: str) -> None:
    with pytest.raises(ValueError, match="AA_MIN_FREE_DISK_GB"):
        disk_space.min_free_gb({"AA_MIN_FREE_DISK_GB": raw})


def test_free_space_under_the_margin_refuses_with_the_figures(tmp_path: Path) -> None:
    found = disk_space.measure(tmp_path, {}, disk_usage=_usage(7.3))
    assert not found.ok
    assert (found.free_gb, found.total_gb) == (7.3, 500.0)
    refusal = found.refusal()
    assert "REFUSED" in refusal and str(tmp_path) in refusal
    assert "7.3 GB" in refusal and f"{disk_space.DEFAULT_MIN_FREE_DISK_GB:g} GB" in refusal
    assert "AA_MIN_FREE_DISK_GB" in refusal and "docker builder prune" in refusal


def test_free_space_over_the_margin_passes_and_says_the_figures(tmp_path: Path) -> None:
    found = disk_space.measure(tmp_path, {"AA_MIN_FREE_DISK_GB": "20"}, disk_usage=_usage(401.0))
    assert found.ok and found.refusal() == ""
    assert found.line() == (
        f"free disk: 401.0 GB of 500.0 GB at {tmp_path} (margin 20 GB, AA_MIN_FREE_DISK_GB)"
    )
    assert found.record() == {
        "path": str(tmp_path),
        "free_gb": 401.0,
        "total_gb": 500.0,
        "required_gb": 20.0,
        "source": "AA_MIN_FREE_DISK_GB",
        "ok": True,
    }


def test_a_margin_of_zero_switches_the_refusal_off(tmp_path: Path) -> None:
    found = disk_space.measure(tmp_path, {"AA_MIN_FREE_DISK_GB": "0"}, disk_usage=_usage(0.1))
    assert found.ok


def test_a_runs_root_that_does_not_exist_yet_is_measured_at_its_parent(tmp_path: Path) -> None:
    asked: list[Path] = []

    def usage(path: Any) -> Any:
        asked.append(Path(path))
        return _usage(100.0)(path)

    found = disk_space.measure(tmp_path / "runs" / "later", {}, disk_usage=usage)
    assert asked == [tmp_path] and found.path == str(tmp_path / "runs" / "later")


def test_a_disk_that_cannot_be_measured_is_recorded_not_refused(tmp_path: Path) -> None:
    def broken(path: Any) -> Any:
        raise OSError("no such device")

    found = disk_space.measure(tmp_path, {}, disk_usage=broken)
    assert found.ok and found.free_gb is None
    assert "not measured" in found.line() and found.record()["free_gb"] is None


def test_a_launch_under_the_margin_is_refused_before_the_run_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AA_MIN_FREE_DISK_GB", "999999999")
    assert _drive(tmp_path, monkeypatch) == abx_benchmark.EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "free disk: REFUSED" in err and "999999999 GB" in err
    assert not (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).exists()


def test_a_dry_run_rehearses_the_refusal_and_records_the_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AA_MIN_FREE_DISK_GB", "999999999")
    assert _drive(tmp_path, monkeypatch, "--dry-run") == 4
    assert "> WOULD-REFUSE: free disk: REFUSED" in capsys.readouterr().err
    meta = json.loads(
        (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["free_disk"]["ok"] is False and meta["free_disk"]["required_gb"] == 999999999.0
    assert meta["free_disk"]["free_gb"] > 0


def test_a_launch_with_room_says_the_figures_and_records_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AA_MIN_FREE_DISK_GB", "0.001")
    assert _drive(tmp_path, monkeypatch, "--dry-run") == 4
    err = capsys.readouterr().err
    assert "free disk: " in err and "REFUSED" not in err
    meta = json.loads(
        (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["free_disk"]["ok"] is True and meta["free_disk"]["source"] == "AA_MIN_FREE_DISK_GB"


# --- (b) a gate row that failed for lack of space --------------------------------------------------

#: One shape of a no-space install failure: the linker says it in the middle of a native build,
#: and the closing lines - all a row keeps as its tail - speak of the build tool alone.
LINK_NO_SPACE = (
    "npm warn deprecated left-pad@1.0.0: use String.prototype.padStart\n"
    "npm error gyp info spawn make\n"
    "npm error /usr/bin/ld: final link failed: No space left on device\n"
    "npm error collect2: error: ld returned 1 exit status\n"
    + "npm error make[1]: *** [Makefile:55: examples] Error 2\n" * 60
    + "npm error gyp ERR! cwd /ws/node_modules/native-queue\n"
    "npm error gyp ERR! not ok\n"
)
#: ... and the other shape: the unpacker says it on every closing line.
UNPACK_NO_SPACE = (
    "npm warn tar TAR_ENTRY_ERROR ENOSPC: no space left on device, open "
    "'/ws/node_modules/@tiny/types/index.d.ts'\n" * 6
    + "npm error A complete log of this run can be found in: /home/node/.npm/_logs/x-debug-0.log\n"
)
BASELINE = {f"alpha::tap::t{i}": "pass" for i in range(40)}


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs: dict[str, RepoRun],
    baselines: dict[str, dict[str, str]],
) -> tuple[GateResult, list[str], list[str]]:
    repos: dict[str, Path] = {}
    for name in runs:
        clone = tmp_path / "arm" / name
        clone.mkdir(parents=True)
        (clone / "package.json").write_text(
            json.dumps({"name": f"@tiny/{name}", "scripts": {"test": "tape test/*.js"}}),
            encoding="utf-8",
        )
        repos[name] = clone
    ran: list[str] = []
    asked: list[str] = []

    def fake_run(repo_dir: Path, *args: Any, **kwargs: Any) -> RepoRun:
        ran.append(repo_dir.name)
        return runs[repo_dir.name]

    def baseline_for(name: str) -> dict[str, str]:
        asked.append(name)
        return dict(baselines[name])

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    members: dict[str, Any] = {name: object() for name in runs}
    g = node_gate.run_node_gate(
        repos,
        members,
        baseline_for,
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )
    return g, ran, asked


def test_the_text_of_a_full_disk_is_recognised() -> None:
    assert out_of_space(LINK_NO_SPACE) and out_of_space(UNPACK_NO_SPACE)
    assert out_of_space("OSError: [Errno 28] No space left on device: '/runs/r/gate-a-1/alpha'")
    assert not out_of_space("npm error gyp ERR! not ok\n") and not out_of_space("")
    assert classify_failure(UNPACK_NO_SPACE) == NO_SPACE == "no_space"
    assert FAILURE_CLASSES[0] == NO_SPACE, "asked first: a full disk breaks whatever was running"


@pytest.mark.parametrize("stdout", [LINK_NO_SPACE, UNPACK_NO_SPACE], ids=["linker", "unpacker"])
def test_a_failed_install_on_a_full_disk_counts_no_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    """Every baseline id of a no-space run that left nothing to read is no regression."""
    g, ran, asked = _gate(
        tmp_path,
        monkeypatch,
        {
            "alpha": canned(stdout, exit_code=1, installed=False),
            "beta": canned(tap("ok one", "ok two")),
        },
        {"alpha": BASELINE, "beta": {"beta::tap::one": "pass", "beta::tap::two": "pass"}},
    )
    row = g.by_service["alpha"]
    assert row["failure_class"] == NO_SPACE and row["unmeasured"] is True
    assert row["regressions"] == [] and "vanished" not in row and "unreadable" not in row
    assert (row["built"], row["compiled"], row["tests"]) == ("failure", False, 0)
    assert ran == ["alpha", "beta"], "run once - a full disk is not retried"
    assert asked == ["beta"], "no baseline is asked for a row that measured nothing"
    assert g.regressions == [] and g.not_measured == NO_SPACE
    assert (
        g.summary == "2 repositories; 2 tests; 0 failing; 0 regressions; 1 not measured - no space"
        "; verified 1 of 2 changed repositories"
    )
    assert not g.compiled and not g.no_regressions, "an unmeasured gate does not read clean"
    assert g.as_dict()["not_measured"] == NO_SPACE


def test_a_gate_copy_that_found_no_room_is_a_no_space_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_room(src: Path, dst: Path, *, skip: Any) -> int:
        raise OSError(errno.ENOSPC, "No space left on device", str(dst))

    monkeypatch.setattr(node_gate, "_copy_tree", no_room)
    g, ran, asked = _gate(tmp_path, monkeypatch, {"alpha": canned(tap("ok one"))}, {"alpha": {}})
    row = g.by_service["alpha"]
    assert ran == [] and asked == []
    assert row["failure_class"] == NO_SPACE and row["unmeasured"] is True
    assert any("gate copy failed" in finding for finding in g.findings)
    assert g.summary.endswith("; 1 not measured - no space") and g.not_measured == NO_SPACE


def test_a_copy_that_failed_for_another_reason_keeps_its_plain_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(src: Path, dst: Path, *, skip: Any) -> int:
        raise PermissionError(errno.EACCES, "Permission denied", str(dst))

    monkeypatch.setattr(node_gate, "_copy_tree", denied)
    g, _, _ = _gate(tmp_path, monkeypatch, {"alpha": canned(tap("ok one"))}, {"alpha": {}})
    assert "failure_class" not in g.by_service["alpha"] and g.not_measured == ""
    assert "not measured" not in g.summary and "not_measured" not in g.as_dict()


def test_a_run_that_reported_its_tests_is_measured_whatever_it_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A test about a full disk prints the words; the row has outcomes and is compared as ever."""
    report = tap("ok one", "not ok two") + "# simulated ENOSPC: no space left on device\n"
    g, _, asked = _gate(
        tmp_path,
        monkeypatch,
        {"alpha": canned(report, exit_code=1)},
        {"alpha": {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}},
    )
    row = g.by_service["alpha"]
    assert asked == ["alpha"] and row["regressions"] == ["alpha::tap::two"]
    assert row["failure_class"] != NO_SPACE and g.not_measured == ""


def test_a_build_failure_that_is_not_a_full_disk_still_counts_what_vanished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, _, _ = _gate(
        tmp_path,
        monkeypatch,
        {"alpha": canned("npm error gyp ERR! not ok\n", exit_code=1, installed=False)},
        {"alpha": BASELINE},
    )
    assert len(g.regressions) == len(BASELINE) and g.not_measured == ""
    assert exit_id("alpha") not in g.regressions


def test_a_baseline_run_on_a_full_disk_is_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached failing baseline would turn the repository `not gated` for every later run."""
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "_baselines"
    monkeypatch.setattr(
        node_gate, "run_repo", lambda *args, **kwargs: canned(UNPACK_NO_SPACE, exit_code=1)
    )
    with pytest.raises(BaselineUnusable, match="no space"):
        baseline_outcomes_node(
            tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / ".npm", 60
        )
    assert not baseline_cache_path(cache, member).exists()


def test_the_maven_gate_is_not_measured_on_a_full_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pom(tmp_path, "svc-a", _POM_WITH_NAME.format(artifact="svc-a", name="svc-a"))
    stdout = (
        "[ERROR] Failed to execute goal on project svc-a: Could not transfer artifact: "
        "No space left on device\n[INFO] BUILD FAILURE\n"
    )
    _fake_build(monkeypatch, {}, stdout)
    baseline = {"C#one": "pass", "C#two": "pass"}
    g = run_gate(tmp_path, ("svc-a",), tmp_path / "m2", 60, baseline, "/rt")
    assert g.ran and not g.compiled and g.regressions == [] and g.not_measured == NO_SPACE
    assert g.summary.startswith("gate not measured for lack of space")
    assert g.as_dict()["not_measured"] == NO_SPACE


def test_a_maven_gate_that_built_is_measured_whatever_a_test_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_pom(tmp_path, "svc-a", _POM_WITH_NAME.format(artifact="svc-a", name="svc-a"))
    stdout = "simulated: No space left on device\n[INFO] BUILD SUCCESS\n"
    _fake_build(monkeypatch, {"svc-a": {"one": "pass"}}, stdout)
    g = maven.run_gate(tmp_path, ("svc-a",), tmp_path / "m2", 60, {}, "/rt")
    assert g.compiled and g.not_measured == "" and "not_measured" not in g.as_dict()


# --- the verdict line ------------------------------------------------------------------------------


def _trial(arm: str, **gate: Any) -> Trial:
    trial = Trial(task_id="t", arm=arm, trial=1, status="ok")
    trial.score.detail.update(gate)
    return trial


def test_the_verdict_line_says_which_arms_gate_was_not_measured() -> None:
    trials = [
        _trial("a", gate={"summary": "s", "not_measured": NO_SPACE}),
        _trial("b", gate={"summary": "s"}),
        _trial("x", gate_error="OSError: [Errno 28] No space left on device: '/runs/r/gate-x-1'"),
    ]
    assert abx_benchmark.gates_without_space(trials) == ["a", "x"]
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, trials) == (
        "PASS - gate not measured for lack of space: arm a, arm x"
    )
    assert abx_benchmark.verdict_line(1, trials).startswith("FAIL (exit 1) - gate not measured")


def test_the_verdict_line_is_unchanged_when_every_gate_was_measured() -> None:
    trials = [_trial("a", gate={"summary": "s"}), _trial("x")]
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, trials) == "PASS"
    assert abx_benchmark.verdict_line(3, []) == "FAIL (exit 3)"


# --- the documents ---------------------------------------------------------------------------------
