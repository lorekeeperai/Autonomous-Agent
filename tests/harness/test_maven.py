"""Tests for the differential validation gate.

No container is started. What is tested is the part that decides the verdict - surefire
parsing, the pass/fail differential, and every degradation path - because that is where a
gate goes quietly wrong. The container invocation itself is a subprocess call with a
fixed argument list; the judgement it feeds is what needs pinning.

The central assertion is that **a test already failing at the pin is not a regression**.
Get that wrong and the gate fails every trial in both arms, which is what an absolute
gate would do and why this one is differential.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import maven
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY, BuildOverlay
from autonomous_agent.harness.maven import (
    BUILT_FAILURE,
    BUILT_SKIPPED,
    BUILT_SUCCESS,
    BUILT_UNKNOWN,
    GateResult,
    module_reactor_names,
    parse_reactor_summary,
    parse_surefire,
    parse_surefire_by_module,
    reactor_status,
    run_gate,
)

_REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="{cls}" tests="{n}">
{cases}
</testsuite>
"""


def _write_reports(worktree: Path, module: str, cases: dict[str, str]) -> None:
    """A surefire report tree shaped the way maven actually writes one."""
    out = worktree / module / "target" / "surefire-reports"
    out.mkdir(parents=True, exist_ok=True)
    body = []
    for name, outcome in cases.items():
        if outcome == "pass":
            body.append(f'  <testcase classname="C" name="{name}"/>')
        elif outcome == "fail":
            body.append(f'  <testcase classname="C" name="{name}"><failure>x</failure></testcase>')
        else:
            body.append(f'  <testcase classname="C" name="{name}"><error>x</error></testcase>')
    (out / "TEST-C.xml").write_text(_REPORT.format(cls="C", n=len(cases), cases="\n".join(body)))


def test_parse_surefire_reads_pass_fail_and_error(tmp_path: Path) -> None:
    _write_reports(tmp_path, "ts-a", {"ok": "pass", "broke": "fail", "blew_up": "error"})
    assert parse_surefire(tmp_path) == {
        "C#ok": "pass",
        "C#broke": "fail",
        "C#blew_up": "fail",
    }, "an error counts as a failure, like a failure does"


def test_a_malformed_report_is_skipped_not_fatal(tmp_path: Path) -> None:
    """One bad report must not fail the gate - it would fail every trial equally."""
    _write_reports(tmp_path, "ts-a", {"ok": "pass"})
    bad = tmp_path / "ts-b" / "target" / "surefire-reports"
    bad.mkdir(parents=True)
    (bad / "TEST-truncated.xml").write_text("<testsuite><testcase ")
    assert parse_surefire(tmp_path) == {"C#ok": "pass"}


def _gate(monkeypatch: pytest.MonkeyPatch, current: dict[str, str], stdout: str = "") -> object:
    """Run the gate with the container replaced by a canned surefire result."""

    class _Proc:
        def __init__(self) -> None:
            self.stdout = stdout
            self.returncode = 0

    monkeypatch.setattr(maven, "_mvn", lambda *a, **k: _Proc())
    monkeypatch.setattr(maven, "parse_surefire", lambda _wt: current)
    return current


def test_a_pre_existing_failure_is_not_a_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole reason the gate is differential.

    The corpus ships red: `ts-station-service` alone fails one test and errors on seven
    at the pin, on code no arm touched. An absolute gate would fail every trial in both
    arms and separate nothing.
    """
    baseline = {"C#already_red": "fail", "C#green": "pass"}
    _gate(monkeypatch, {"C#already_red": "fail", "C#green": "pass"})
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, baseline, "/fake/runtime")
    assert g.regressions == []
    assert g.no_regressions is True
    assert g.current_failures == 1, "the failure is still counted, just not blamed on the arm"
    assert g.baseline_failures == 1


def test_breaking_a_passing_test_is_a_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {"C#already_red": "fail", "C#green": "pass"}
    _gate(monkeypatch, {"C#already_red": "fail", "C#green": "fail"})
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, baseline, "/fake/runtime")
    assert g.regressions == ["C#green"]
    assert g.no_regressions is False


def test_fixing_a_failing_test_is_credited_not_penalised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {"C#already_red": "fail"}
    _gate(monkeypatch, {"C#already_red": "pass"})
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, baseline, "/fake/runtime")
    assert g.newly_passing == ["C#already_red"]
    assert g.regressions == []
    assert g.no_regressions is True


def test_no_surefire_output_reads_as_a_compile_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No reports and no BUILD SUCCESS means it did not compile - a hard fail."""
    _gate(monkeypatch, {}, stdout="[ERROR] /ws/ts-a/src/main/java/A.java:[7,3] cannot find symbol")
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {"C#x": "pass"}, "/fake/runtime")
    assert g.compiled is False
    assert g.no_regressions is False, "a build that did not compile cannot be clean"
    assert "COMPILE FAILURE" in g.summary
    assert "cannot find symbol" in g.summary


def test_a_build_with_no_tests_but_success_still_counts_as_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gate(monkeypatch, {}, stdout="[INFO] BUILD SUCCESS")
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {}, "/fake/runtime")
    assert g.compiled is True
    assert g.no_regressions is True


def test_no_runtime_is_reported_and_never_reads_as_clean(tmp_path: Path) -> None:
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {"C#x": "pass"}, None)
    assert g.ran is False
    assert g.no_regressions is False, "the failure mode that makes a skipped gate look clean"
    assert "no container runtime" in g.summary


def test_no_modules_is_reported_rather_than_silently_passing(tmp_path: Path) -> None:
    g = run_gate(tmp_path, (), tmp_path / "m2", 60, {}, "/fake/runtime")
    assert g.ran is False
    assert g.no_regressions is False
    assert "no modules" in g.summary


def test_a_timeout_is_an_unknown_outcome_not_a_clean_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    def _boom(*a: object, **k: object) -> None:
        raise processes.timed_out(cmd="mvn", timeout=60)

    monkeypatch.setattr(maven, "_mvn", _boom)
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {}, "/fake/runtime")
    assert g.ran is True
    assert g.compiled is False
    assert g.no_regressions is False
    assert "timed out" in g.summary


def test_gate_result_round_trips_its_derived_verdict() -> None:
    g = GateResult(ran=True, compiled=True, regressions=["C#x"])
    assert g.as_dict()["no_regressions"] is False
    assert GateResult(ran=True, compiled=True).as_dict()["no_regressions"] is True
    # The per-service verdict rides along, and a fresh result has none.
    assert GateResult().as_dict()["by_service"] == {}
    verdict = {
        "ts-a": {
            "built": BUILT_SUCCESS,
            "compiled": True,
            "tests": 2,
            "failures": 1,
            "regressions": ["C#x"],
            "newly_passing": [],
        }
    }
    assert (
        GateResult(ran=True, compiled=True, by_service=verdict).as_dict()["by_service"] == verdict
    )


def test_runtime_discovery_probes_rather_than_trusting_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name on PATH is not evidence it can run containers.

    A machine can have both `finch` and `docker` on PATH with neither responding.
    Discovery therefore runs the candidate; `which` alone would report a working gate
    that cannot start a container.
    """
    import subprocess

    monkeypatch.setattr(maven.shutil, "which", lambda name: f"/usr/bin/{name}")

    class _Proc:
        def __init__(self, rc: int) -> None:
            self.returncode = rc

    calls: list[str] = []

    def _probe(cmd: list[str], **k: object) -> _Proc:
        calls.append(cmd[0])
        # Only the third candidate actually answers.
        return _Proc(0 if cmd[0].endswith("docker") else 1)

    monkeypatch.setattr(subprocess, "run", _probe)
    found = maven.find_container_runtime()
    assert found is not None and found.endswith("docker")
    assert calls[0] != found, "earlier candidates were probed and rejected, not skipped"


def test_an_empty_baseline_is_refused_rather_than_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A baseline of zero tests makes every later gate vacuous, so it must not be cached.

    A container that fails instantly
    - a bad mount, a reactor that does not contain the module, an image that will not start -
    parses to `{}`; cached as a valid baseline, every subsequent trial
    would compare against nothing, find no regressions, and report a clean gate,
    indistinguishable from a passing run.
    """

    class _Proc:
        returncode = 1
        stdout = "[ERROR] Could not find the selected project in the reactor: ts-a"
        stderr = ""

    monkeypatch.setattr(maven, "_mvn", lambda *a, **k: _Proc())
    monkeypatch.setattr(maven, "parse_surefire", lambda _wt: {})
    monkeypatch.setattr(maven, "make_worktree", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(
        "autonomous_agent.harness.corpus.make_worktree",
        lambda root, dest, sha, overlay=None: dest.mkdir(parents=True),
    )
    monkeypatch.setattr("autonomous_agent.harness.corpus.remove_worktree", lambda root, dest: None)

    with pytest.raises(maven.BaselineUnusable, match="reactor"):
        maven.baseline_outcomes(
            tmp_path, "deadbeef", ("ts-a",), tmp_path / "m2", tmp_path / "cache", "/fake/runtime"
        )
    assert not list((tmp_path / "cache").glob("baseline-*.json")), "nothing may be cached"


# --- the gate per service -----------------------------------------------------------

#: Captured from one real containerised
#: `mvn -B -fae -pl ts-common,ts-notification-service,ts-execute-service -am test` on a fresh
#: worktree at the Train Ticket pin. `ts-service-cluster` is the root pom and matches no module; `ts-execute-service`
#: is FAILURE *with* surefire reports because the corpus ships red there (7 tests, 4 errors).
_REACTOR_SUMMARY_17_09_2026 = """\
[INFO] ------------------------------------------------------------------------
[INFO] Reactor Summary:
[INFO] 
[INFO] ts-service-cluster 0.1.0 ........................... SUCCESS [  0.838 s]
[INFO] ts-common 0.1.0 .................................... SUCCESS [  3.124 s]
[INFO] ts-notification-service 1.0 ........................ SUCCESS [  6.751 s]
[INFO] ts-execute-service 1.0 ............................. FAILURE [  5.766 s]
[INFO] ------------------------------------------------------------------------
[INFO] BUILD FAILURE
"""

_POM_WITH_NAME = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
    <parent><artifactId>ts-service</artifactId><groupId>org.services</groupId></parent>
    <artifactId>{artifact}</artifactId>
    <name>{name}</name>
</project>
"""

#: The `ts-common/pom.xml` shape at the pin: no `<name>`, and the first `<artifactId>` in file
#: order belongs to the `<parent>` - the project's own is the direct child of `<project>`.
_POM_PARENT_FIRST_NO_NAME = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
    <parent>
        <artifactId>ts-service</artifactId>
        <groupId>org.services</groupId>
        <version>0.1.0</version>
    </parent>
    <modelVersion>4.0.0</modelVersion>
    <artifactId>{artifact}</artifactId>
    <dependencies><dependency><artifactId>jjwt</artifactId></dependency></dependencies>
</project>
"""


def _write_pom(worktree: Path, module: str, body: str) -> None:
    (worktree / module).mkdir(parents=True, exist_ok=True)
    (worktree / module / "pom.xml").write_text(body, encoding="utf-8")


def test_reactor_summary_parses_success_failure_and_skipped_rows() -> None:
    """The real capture, plus the two shapes it does not contain, labelled as such.

    The SUCCESS/FAILURE rows are a real capture verbatim. A SKIPPED row (Maven prints
    no timing for one) and labels with spaces and dots follow the documented Maven 3.8
    format - the pinned corpus has no module of either shape, so they could not be captured.
    """
    stdout = _REACTOR_SUMMARY_17_09_2026 + (
        "[INFO] ts-order-service 1.0 ................................ SKIPPED\n"
        "[INFO] Train Ticket Parent Project 1.0.0-SNAPSHOT ......... SUCCESS [  0.104 s]\n"
        "[INFO] org.example.dotted.name 2.0.1 ...................... FAILURE [ 12.007 s]\n"
        "[INFO] Total time:  17.136 s\n"
        "[ERROR] Failed to execute goal on project ts-execute-service: There are test failures.\n"
    )
    assert parse_reactor_summary(stdout) == {
        "ts-service-cluster 0.1.0": BUILT_SUCCESS,
        "ts-common 0.1.0": BUILT_SUCCESS,
        "ts-notification-service 1.0": BUILT_SUCCESS,
        "ts-execute-service 1.0": BUILT_FAILURE,
        "ts-order-service 1.0": BUILT_SKIPPED,
        "Train Ticket Parent Project 1.0.0-SNAPSHOT": BUILT_SUCCESS,
        "org.example.dotted.name 2.0.1": BUILT_FAILURE,
    }, "labels keep their version; BUILD FAILURE, dividers and totals are not rows"
    assert parse_reactor_summary("") == {}


def test_reactor_status_matches_a_label_by_name_or_name_and_space() -> None:
    summary = {
        "ts-order-other-service 1.0": BUILT_FAILURE,
        "ts-order-service 1.0": BUILT_SUCCESS,
        "bare-label": BUILT_SKIPPED,
    }
    assert reactor_status("ts-order-service", summary) == BUILT_SUCCESS
    assert reactor_status("ts-order-other-service", summary) == BUILT_FAILURE
    assert reactor_status("bare-label", summary) == BUILT_SKIPPED, "a label with no version"
    assert reactor_status("ts-order", summary) == BUILT_UNKNOWN, "a prefix is not a name"
    assert reactor_status("ts-missing", {}) == BUILT_UNKNOWN


def test_module_names_come_from_pom_name_then_artifact_id_then_directory(tmp_path: Path) -> None:
    _write_pom(tmp_path, "ts-named", _POM_WITH_NAME.format(artifact="named-artifact", name="Named"))
    _write_pom(tmp_path, "ts-common", _POM_PARENT_FIRST_NO_NAME.format(artifact="ts-common"))
    # The directory and its own artifactId differ, so the test can tell which one was read.
    _write_pom(tmp_path, "ts-dir", _POM_PARENT_FIRST_NO_NAME.format(artifact="ts-artifact"))
    _write_pom(tmp_path, "ts-broken", "<project><artifactId>never")
    (tmp_path / "ts-no-pom").mkdir()
    assert module_reactor_names(
        tmp_path, ("ts-named", "ts-common", "ts-dir", "ts-broken", "ts-no-pom", "ts-absent")
    ) == {
        "ts-named": "Named",
        "ts-common": "ts-common",
        "ts-dir": "ts-artifact",
        "ts-broken": "ts-broken",
        "ts-no-pom": "ts-no-pom",
        "ts-absent": "ts-absent",
    }, "own <name>, else own <artifactId> (never the <parent>'s), else the directory"


def test_surefire_outcomes_are_grouped_by_module(tmp_path: Path) -> None:
    _write_reports(tmp_path, "ts-a", {"ok": "pass", "broke": "fail"})
    _write_reports(tmp_path, "ts-b", {"blew_up": "error"})
    (tmp_path / "ts-c").mkdir()  # a module with no reports has no entry
    assert parse_surefire_by_module(tmp_path) == {
        "ts-a": {"C#ok": "pass", "C#broke": "fail"},
        "ts-b": {"C#blew_up": "fail"},
    }
    assert parse_surefire(tmp_path) == {
        "C#ok": "pass",
        "C#broke": "fail",
        "C#blew_up": "fail",
    }, "the flat view is unchanged"


def _fake_build(
    monkeypatch: pytest.MonkeyPatch, reports: dict[str, dict[str, str]], stdout: str
) -> None:
    """Replace the container with a runner that writes surefire XML and prints a summary."""

    class _Proc:
        def __init__(self) -> None:
            self.stdout = stdout
            self.returncode = 1 if "BUILD FAILURE" in stdout else 0

    def _run(worktree: Path, *a: object, **k: object) -> _Proc:
        for module, cases in reports.items():
            _write_reports(worktree, module, cases)
        return _Proc()

    monkeypatch.setattr(maven, "_mvn", _run)


def test_run_gate_records_a_verdict_per_service_and_unknown_for_an_unmapped_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real run, replayed through the gate with the poms shaped as at the pin.

    `ts-common` has no `<name>` and a parent-first `<artifactId>`; `ts-execute-service` is
    FAILURE with reports, so it *compiled* and its red tests are baseline failures, not
    regressions; `ts-unmapped` is in `modules` but has no summary row, so it is `unknown`.
    """
    _write_pom(tmp_path, "ts-common", _POM_PARENT_FIRST_NO_NAME.format(artifact="ts-common"))
    for module in ("ts-notification-service", "ts-execute-service", "ts-unmapped"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _fake_build(
        monkeypatch,
        {
            "ts-notification-service": {"a": "pass", "b": "fail"},
            "ts-execute-service": {"e1": "error", "e2": "error", "e3": "error", "e4": "error"},
        },
        _REACTOR_SUMMARY_17_09_2026,
    )
    baseline = {"C#a": "pass", "C#b": "pass", "C#e1": "fail", "C#e2": "fail", "C#e3": "fail"}
    modules = ("ts-common", "ts-notification-service", "ts-execute-service", "ts-unmapped")
    g = run_gate(tmp_path, modules, tmp_path / "m2", 60, baseline, "/fake/runtime")

    assert g.ran is True
    assert g.compiled is True and g.regressions == ["C#b"] and g.tests_total == 6
    assert set(g.by_service) == set(modules)
    assert g.by_service["ts-common"] == {
        "built": BUILT_SUCCESS,
        "compiled": True,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
    }, "matched through its own artifactId, not the parent's; no tests to run"
    assert g.by_service["ts-notification-service"] == {
        "built": BUILT_SUCCESS,
        "compiled": True,
        "tests": 2,
        "failures": 1,
        "regressions": ["C#b"],
        "newly_passing": [],
    }
    assert g.by_service["ts-execute-service"] == {
        "built": BUILT_FAILURE,
        "compiled": True,
        "tests": 4,
        "failures": 4,
        "regressions": [],
        "newly_passing": [],
    }, "FAILURE with surefire output is a module that built and has red tests"
    assert g.by_service["ts-unmapped"] == {
        "built": BUILT_UNKNOWN,
        "compiled": False,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
    }, "no row and no reports: the gate does not know, and says so"
    assert g.as_dict()["by_service"] == g.by_service


def test_a_compile_failure_in_one_module_is_recorded_there_and_leaves_the_top_level_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two modules, one compile failure: `built` is per module.

    Also covers a module that is not in `modules` but has surefire output (`-am` built it),
    which gets an entry of its own.
    """
    for module in ("ts-good", "ts-bad", "ts-upstream"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _fake_build(
        monkeypatch,
        {"ts-good": {"ok": "pass"}, "ts-upstream": {"up": "pass"}},
        "[INFO] Reactor Summary:\n"
        "[INFO] \n"
        "[INFO] ts-upstream 1.0 ................................... SUCCESS [  1.000 s]\n"
        "[INFO] ts-good 1.0 ....................................... SUCCESS [  2.000 s]\n"
        "[INFO] ts-bad 1.0 ........................................ FAILURE [  0.500 s]\n"
        "[INFO] BUILD FAILURE\n"
        "[ERROR] /ws/ts-bad/src/main/java/A.java:[7,3] cannot find symbol\n",
    )
    g = run_gate(tmp_path, ("ts-good", "ts-bad"), tmp_path / "m2", 60, {"C#up": "fail"}, "/rt")
    assert g.compiled is True, "the top-level rule is unchanged: surefire output means compiled"
    assert g.regressions == [] and g.newly_passing == ["C#up"] and g.tests_total == 2
    assert list(g.by_service) == ["ts-good", "ts-bad", "ts-upstream"], "modules first, then extras"
    assert g.by_service["ts-bad"]["built"] == BUILT_FAILURE
    assert g.by_service["ts-bad"]["compiled"] is False, "FAILURE without reports did not compile"
    assert g.by_service["ts-good"]["compiled"] is True
    assert g.by_service["ts-upstream"] == {
        "built": BUILT_SUCCESS,
        "compiled": True,
        "tests": 1,
        "failures": 0,
        "regressions": [],
        "newly_passing": ["C#up"],
    }


def test_by_service_is_empty_on_the_skipped_and_timed_out_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    assert run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {}, None).by_service == {}
    assert run_gate(tmp_path, (), tmp_path / "m2", 60, {}, "/fake/runtime").by_service == {}

    def _boom(*a: object, **k: object) -> None:
        raise processes.timed_out(cmd="mvn", timeout=60)

    monkeypatch.setattr(maven, "_mvn", _boom)
    timed_out = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {}, "/fake/runtime")
    assert timed_out.ran is True and timed_out.by_service == {}
    assert timed_out.as_dict()["by_service"] == {}


def test_restore_ownership_chowns_through_a_throwaway_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate's container writes `target/` as root into the bind-mounted tree; a
    second, throwaway container on the same image hands the tree back to the host user - no
    sudo, no change to how Maven runs. Warn-only: a failure is a string, never an exception."""
    import subprocess as sp

    seen: list[list[str]] = []
    rc: list[int] = [0]
    err: list[str] = [""]

    def fake_run(cmd: list[str], **kwargs: object) -> sp.CompletedProcess[str]:
        seen.append(list(cmd))
        return processes.completed(cmd, rc[0], stdout="", stderr=err[0])

    monkeypatch.setattr(maven.processes, "run", fake_run)
    verdict = maven.restore_ownership(tmp_path, "/usr/bin/docker", uid=1000, gid=1000)
    assert verdict == "restored"
    assert seen == [
        [
            "/usr/bin/docker",
            "run",
            "--rm",
            "-v",
            f"{tmp_path}:/ws",
            maven.MAVEN_IMAGE,
            "chown",
            "-R",
            "1000:1000",
            "/ws",
        ]
    ]
    rc[0], err[0] = 125, "permission denied"
    assert maven.restore_ownership(tmp_path, "/usr/bin/docker").startswith(
        "failed: permission denied"
    )
    assert maven.restore_ownership(tmp_path, None) == "skipped: no runtime"

    def boom(cmd: list[str], **kwargs: object) -> sp.CompletedProcess[str]:
        raise processes.timed_out(cmd, 1)

    monkeypatch.setattr(maven.processes, "run", boom)
    assert maven.restore_ownership(tmp_path, "/usr/bin/docker").startswith("failed: TimeoutExpired")


def test_the_gate_image_is_corretto_21() -> None:
    """The gate builds under JDK 21, not Java 8: a Java 8 image cannot
    compile a module whose test sources use `InputStream.readAllBytes()` (Java 9+), and the corpus's
    jacoco 0.8.2 crashes surefire's fork under JDK 17 - so the toolchain is the one
    JDK both the gate and the sandbox can build on. The same constant feeds `_mvn` and
    `restore_ownership`, so pinning it here pins both."""
    assert maven.MAVEN_IMAGE == "maven:3.9.9-amazoncorretto-21"
    assert "amazoncorretto-21" in maven.MAVEN_IMAGE


def test_the_baseline_key_carries_the_overlay_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The baseline is keyed on `(sha, modules, overlay.id)`.

    A baseline built from the untouched Java 8 tree must never be diffed against a trial built under
    the `java21` overlay - the overlay moves Lombok, Byte Buddy and jacoco, so the two trees' test
    outcomes are not the same population. The key without an overlay is the `(sha, modules)` formula
    byte for byte, so a baseline recorded without an overlay still resolves. The first half
    checks the pure key function; the second half shows `baseline_outcomes` handing
    the overlay to `make_worktree` and naming its cache file by the same key.
    """
    modules = ("ts-b", "ts-a")
    plain = maven.baseline_key("313886e", modules)
    assert plain == hashlib.sha256(b"313886e:ts-a,ts-b").hexdigest()[:16], "recorded baselines"
    overlaid = maven.baseline_key("313886e", modules, JAVA21_OVERLAY)
    assert overlaid == hashlib.sha256(b"313886e:ts-a,ts-b:java21").hexdigest()[:16]
    assert overlaid != plain

    seen: dict[str, object] = {}

    def fake_make_worktree(
        root: Path, dest: Path, sha: str, *, overlay: BuildOverlay | None = None
    ) -> Path:
        seen["overlay"], seen["dest"] = overlay, dest
        dest.mkdir(parents=True)
        return dest

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr("autonomous_agent.harness.corpus.make_worktree", fake_make_worktree)
    monkeypatch.setattr("autonomous_agent.harness.corpus.remove_worktree", lambda root, dest: None)
    monkeypatch.setattr(maven, "_mvn", lambda *a, **k: _Proc())
    monkeypatch.setattr(maven, "parse_surefire", lambda _wt: {"C#t": "pass"})
    cache = tmp_path / "cache"
    outcomes = maven.baseline_outcomes(
        tmp_path,
        "313886e",
        modules,
        tmp_path / "m2",
        cache,
        "/fake/runtime",
        overlay=JAVA21_OVERLAY,
    )
    assert outcomes == {"C#t": "pass"}
    assert seen["overlay"] is JAVA21_OVERLAY, "the baseline worktree carries the overlay"
    assert Path(str(seen["dest"])).name == f"baseline-wt-{overlaid}"
    assert (cache / f"baseline-{overlaid}.json").exists()
    assert not (cache / f"baseline-{plain}.json").exists(), "a Java 8 baseline is never reused"
