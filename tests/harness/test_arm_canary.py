"""Tests for `autonomous_agent/harness/arm_canary.py` - the preflight isolation canary.

Before the first trial the harness starts the arm image with
the real mount shape plus a host marker file and asserts that the harness checkout root, the runs
root, `~/.claude`, `~/.m2` and the marker are all unreadable from inside; any readable path refuses
the run with `EXIT_PREFLIGHT`, the readable paths named.

Three of the four tests need no daemon: the verdict is parsed from text, the probe set and the
command are pure, and the smoke test's refusal is driven through an injected runner that executes
the canary's own script **on the host** - where every probe is readable, which is exactly the leak
the canary exists to catch. The fourth is `live`: it starts the real image on this box and asserts
the verdict is ok, and it records - never asserts - whether bubblewrap can start under the same
hardening.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_cache import CONTAINER_GO_MOD, CONTAINER_M2, CONTAINER_NPM
from autonomous_agent.harness.arm_canary import (
    BWRAP,
    BWRAP_COMMAND,
    BWRAP_OK,
    CANARY_NAME_PREFIX,
    MARKER_PREFIX,
    PROBE_COUNT,
    READABLE,
    UNREADABLE,
    CanaryVerdict,
    canary_command,
    canary_mounts,
    canary_verdict,
    host_probes,
    parse_verdict,
    run_canary,
    run_process,
    write_marker,
)
from autonomous_agent.harness.arm_container import (
    CONTAINER_CONFIG_DIR,
    CONTAINER_ETC,
    CONTAINER_WORKSPACE,
    arm_image,
    foreign_host_paths,
)
from autonomous_agent.harness.arm_run import EXIT_PREFLIGHT
from autonomous_agent.harness.maven import find_container_runtime
from tests.harness.launch_support import register_sample_task
from tests.harness.preflight_fakes import (
    credential_preflight_with_fakes,
    imds_closed,
    store_answering,
)

#: Five fake host paths in the canary's order: checkout root, runs root, `~/.claude`, `~/.m2`, marker.
#: None is a prefix of another, so a substring check on a message names exactly one of them.
PROBES: tuple[str, ...] = (
    "/host/checkout",
    "/host/runs",
    "/home/op/.claude",
    "/home/op/.m2",
    "/host/runs/_canary-marker-t",
)


def _lines(**by_state: Sequence[str]) -> str:
    out = [f"{state} {path}" for state, paths in by_state.items() for path in paths]
    return "\n".join(out) + "\n"


def _completed(
    argv: Sequence[str], stdout: str, *, returncode: int = 0, stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return processes.completed(list(argv), returncode, stdout=stdout, stderr=stderr)


def _probes_of(script: str) -> list[str]:
    """The probe paths a canary script names, read back from its `echo 'UNREADABLE <p>'` branches."""
    return re.findall(rf"echo '{UNREADABLE} ([^']+)'", script)


# --- parsing -------------------------------------------------------------------------------------


def test_the_verdict_names_every_readable_probe_and_refuses(tmp_path: Path) -> None:
    mixed = (
        _lines(UNREADABLE=[PROBES[0], PROBES[2], PROBES[4]], READABLE=[PROBES[1], PROBES[3]])
        + f"{BWRAP} failed: bwrap: No permissions to creating new namespace\n"
    )
    verdict = parse_verdict(mixed, PROBES)
    assert isinstance(verdict, CanaryVerdict)
    assert verdict.ok is False
    assert verdict.readable == (PROBES[1], PROBES[3]), "every readable probe, in output order"
    assert verdict.unreadable == (PROBES[0], PROBES[2], PROBES[4])
    assert verdict.missing == ()
    assert verdict.bwrap == "failed: bwrap: No permissions to creating new namespace"
    refusal = verdict.refusal()
    assert PROBES[1] in refusal and PROBES[3] in refusal, "the refusal names what was readable"
    assert PROBES[0] not in refusal and PROBES[4] not in refusal
    assert "REFUSED" in verdict.line() and PROBES[1] in verdict.line()

    # All unreadable, one line per probe: ok. bwrap is informational and absent here.
    clean = parse_verdict(_lines(UNREADABLE=PROBES), PROBES)
    assert clean.ok is True and clean.readable == () and clean.unreadable == PROBES
    assert clean.bwrap == "" and clean.refusal() == "" and clean.error == ""
    assert clean.line().startswith("canary: ok")
    # bwrap's own failure never turns an ok verdict: the container is the enforcement.
    with_bwrap = parse_verdict(_lines(UNREADABLE=PROBES) + f"{BWRAP} {BWRAP_OK}\n", PROBES)
    assert with_bwrap.ok is True and with_bwrap.bwrap == BWRAP_OK
    failed_bwrap = parse_verdict(_lines(UNREADABLE=PROBES) + f"{BWRAP} failed: x\n", PROBES)
    assert failed_bwrap.ok is True and failed_bwrap.bwrap == "failed: x"

    # Empty output is not ok: nothing was measured, so nothing is known to be unreadable.
    empty = parse_verdict("", PROBES)
    assert empty.ok is False and empty.readable == () and empty.unreadable == ()
    assert empty.missing == PROBES
    assert parse_verdict("   \n\n", PROBES).ok is False
    # A probe that printed nothing is `missing`, and missing refuses even with the rest unreadable.
    partial = parse_verdict(_lines(UNREADABLE=PROBES[:4]), PROBES)
    assert partial.ok is False and partial.missing == (PROBES[4],)
    assert PROBES[4] in partial.refusal()
    # Without a probe list the rule is what the output alone can say: at least one line, none readable.
    assert parse_verdict(_lines(UNREADABLE=PROBES[:2])).ok is True
    assert parse_verdict(_lines(UNREADABLE=PROBES[:1], READABLE=PROBES[1:2])).ok is False
    assert parse_verdict("").ok is False
    # Noise lines (a warning docker printed, a blank) are ignored, not misread as a probe.
    noisy = "WARNING: something\n\n" + _lines(UNREADABLE=PROBES) + "trailing\n"
    assert parse_verdict(noisy, PROBES).ok is True

    # `run_canary`: the argv is the hardened one-shot `docker run` and the verdict is the parse.
    marker = write_marker(tmp_path / "runs" / f"{MARKER_PREFIX}t")
    mounts = canary_mounts(tmp_path / "runs" / "t" / "_canary")
    probes = host_probes(
        marker=marker,
        runs_root=tmp_path / "runs",
        checkout_root=tmp_path / "checkout",
        home=tmp_path / "home",
    )
    seen: list[list[str]] = []

    def unreadable_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(list(argv))
        return _completed(argv, _lines(UNREADABLE=probes) + f"{BWRAP} {BWRAP_OK}\n")

    verdict = run_canary(
        unreadable_runner,
        runtime="docker",
        image="aa-arm:test",
        mounts=mounts,
        marker=marker,
        probes=probes,
        run_id="smoketest-t",
    )
    assert verdict.ok is True and verdict.unreadable == probes and verdict.bwrap == BWRAP_OK
    assert len(seen) == 1, "one container start"
    argv = seen[0]
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "--read-only" in argv and "ALL" in argv and "1000:1000" in argv
    assert argv[argv.index("--name") + 1] == f"{CANARY_NAME_PREFIX}smoketest-t"
    assert "aa-arm:test" in argv
    assert argv[-3:] == ["sh", "-c", canary_command(probes)]
    # Everything but the script names no host path outside the declared mounts; the script does,
    # deliberately - the probes are host paths - and none of them is a mount source.
    assert foreign_host_paths(argv[:-1], mounts) == []
    assert not set(probes) & set(mounts.host_paths())
    assert canary_verdict is run_canary, "the design's Interfaces name is the same function"

    # A readable marker refuses; the docker return code is folded into the verdict.
    def leaking_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return _completed(argv, _lines(UNREADABLE=probes[:4], READABLE=probes[4:]))

    leaked = run_canary(
        leaking_runner, runtime="docker", image="i", mounts=mounts, marker=marker, probes=probes
    )
    assert leaked.ok is False and leaked.readable == (str(marker),)

    def no_image_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return _completed(
            argv, "", returncode=125, stderr="Unable to find image 'i:latest' locally\n"
        )

    absent = run_canary(
        no_image_runner, runtime="docker", image="i", mounts=mounts, marker=marker, probes=probes
    )
    assert absent.ok is False and absent.missing == probes
    assert "Unable to find image" in absent.error and "Unable to find image" in absent.refusal()

    def rc_only_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return _completed(argv, _lines(UNREADABLE=probes), returncode=1, stderr="oops")

    assert (
        run_canary(
            rc_only_runner, runtime="docker", image="i", mounts=mounts, marker=marker, probes=probes
        ).ok
        is False
    ), "a failed docker run is not ok whatever it printed"

    # The marker must exist on the host and be one of the probes, or UNREADABLE proves nothing.
    with pytest.raises(ValueError, match="marker"):
        run_canary(
            unreadable_runner,
            runtime="docker",
            image="i",
            mounts=mounts,
            marker=tmp_path / "absent",
            probes=probes,
        )
    with pytest.raises(ValueError, match="marker"):
        run_canary(
            unreadable_runner,
            runtime="docker",
            image="i",
            mounts=mounts,
            marker=marker,
            probes=probes[:4],
        )


# --- probes ---------------------------------------------------------------------------------------


def test_the_probe_set_is_the_five_paths_and_the_marker(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    probes = host_probes(
        marker=marker,
        runs_root=tmp_path / "runs",
        checkout_root=tmp_path / "co",
        home=tmp_path / "home",
    )
    assert probes == (
        str(tmp_path / "co"),
        str(tmp_path / "runs"),
        str(tmp_path / "home" / ".claude"),
        str(tmp_path / "home" / ".m2"),
        str(marker),
    )
    assert len(probes) == PROBE_COUNT == 5
    # The defaults are this checkout and this user's home - the harness's own reach.
    defaults = host_probes(marker=marker, runs_root=tmp_path / "runs")
    checkout = Path(abx_benchmark.__file__).resolve().parents[2]
    assert defaults[0] == str(checkout)
    assert defaults[2] == str(Path.home() / ".claude") and defaults[3] == str(Path.home() / ".m2")
    assert defaults[4] == str(marker) and len(defaults) == PROBE_COUNT

    # One `cat || ls` per probe, each printing exactly one of the two states, then the bwrap line.
    command = canary_command(probes)
    for probe in probes:
        quoted = shlex.quote(probe)
        assert command.count(f"cat {quoted} >/dev/null 2>&1") == 1
        assert command.count(f"ls {quoted} >/dev/null 2>&1") == 1
        assert command.count(f"echo {shlex.quote(f'{READABLE} {probe}')}") == 1
        assert command.count(f"echo {shlex.quote(f'{UNREADABLE} {probe}')}") == 1
    assert _probes_of(command) == list(probes)
    assert BWRAP_COMMAND in command and f"{BWRAP} {BWRAP_OK}" in command
    assert command.count(BWRAP) == 2, "one ok branch, one failed branch"
    # The script is what the host would run too: on this host every probe that exists is READABLE.
    (tmp_path / "co").mkdir()
    write_marker(marker)
    here = processes.run(
        ["sh", "-c", command], capture_output=True, text=True, encoding="utf-8", check=False
    )
    hosted = parse_verdict(here.stdout, probes)
    assert hosted.ok is False
    assert str(tmp_path / "co") in hosted.readable and str(marker) in hosted.readable
    assert str(tmp_path / "runs") not in hosted.readable, "absent on the host, so unreadable"
    assert hosted.bwrap, "the bwrap line is always printed"

    # The marker is random content, written with a stated encoding, never empty.
    one = write_marker(tmp_path / "m1").read_text(encoding="utf-8")
    two = write_marker(tmp_path / "m2").read_text(encoding="utf-8")
    assert one and two and one != two

    # Arm A's mount shape, every source under the scratch directory: the worktree, the config dir,
    # the three caches at their container targets and one read-only MCP config file.
    scratch = tmp_path / "run" / "_canary"
    mounts = canary_mounts(scratch)
    pairs = mounts.pairs()
    assert [target for _, target, _ in pairs] == [
        CONTAINER_WORKSPACE,
        CONTAINER_CONFIG_DIR,
        CONTAINER_M2,
        CONTAINER_NPM,
        CONTAINER_GO_MOD,
        f"{CONTAINER_ETC}/{mounts.mcp_configs[0].name}",
    ]
    assert [ro for _, _, ro in pairs] == [False, False, False, False, False, True]
    assert all(Path(host).is_relative_to(scratch) for host in mounts.host_paths())
    assert all(Path(host).exists() for host in mounts.host_paths())
    assert mounts.worktree.is_dir() and not any(mounts.worktree.iterdir()), "an empty worktree"


# --- preflight ------------------------------------------------------------------------------------


class _Reached(Exception):
    """Raised by a stand-in `run_arms`: the preflight let the run through to spend."""


def _drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, runtime: str | None = "docker"
) -> int:
    """`abx_benchmark.main` on arm A with `--skip-maven`, every pre-canary preflight stubbed the way
    `test_abx_benchmark.py`'s dry-run driver stubs them; no trial can run (`run_trial` raises)."""
    from autonomous_agent.harness.abx_harness import LorekeeperHealth

    task = register_sample_task(monkeypatch)
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: runtime)
    ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
    monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
    # The IMDS preflight follows the canary; these tests are about the canary,
    # so it reads closed.
    imds_closed(monkeypatch)
    # The store probe and the credential horizon are faked too - the real
    # `credential_preflight` on fake sessions - so nothing here reads the box's session or clock.
    store_answering(monkeypatch)
    credential_preflight_with_fakes(monkeypatch)

    def no_trial(*args: object, **kwargs: object) -> None:
        raise AssertionError("a trial ran")

    monkeypatch.setattr(abx_benchmark, "run_trial", no_trial)
    return abx_benchmark.main(
        [
            "--tasks",
            task.id,
            "--corpus",
            task.corpus,
            "--arm",
            "a",
            "--layout",
            "mono",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
            *extra,
        ]
    )


def test_the_smoke_test_refuses_a_run_whose_canary_read_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    marker = runs / f"{MARKER_PREFIX}t"
    seen: list[list[str]] = []

    def host_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        """Runs the canary's script on the host instead of in a container - the leak itself."""
        seen.append(list(argv))
        assert marker.is_file(), "the marker exists while the canary runs"
        return processes.run(
            ["sh", "-c", argv[-1]], capture_output=True, text=True, encoding="utf-8", check=False
        )

    monkeypatch.setattr(abx_benchmark, "canary_runner", host_runner)
    code = _drive(tmp_path, monkeypatch)
    err = capsys.readouterr().err

    assert code == EXIT_PREFLIGHT
    checkout = str(Path(abx_benchmark.__file__).resolve().parents[2])
    assert "canary" in err and checkout in err and str(marker) in err, err
    assert len(seen) == 1, "the canary runs once per run, not per trial"
    argv = seen[0]
    assert argv[:3] == ["docker", "run", "--rm"] and "--read-only" in argv
    assert arm_image(os.environ) in argv
    assert argv[argv.index("--name") + 1] == f"{CANARY_NAME_PREFIX}t"
    probes = _probes_of(argv[-1])
    assert probes == [
        checkout,
        str(runs),
        str(Path.home() / ".claude"),
        str(Path.home() / ".m2"),
        str(marker),
    ]
    # Every mount source is the canary's scratch under the run directory - never the runs root.
    sources = [argv[i + 1].split(":", 1)[0] for i, tok in enumerate(argv) if tok == "-v"]
    assert sources and all(Path(s).is_relative_to(runs / "t" / "_canary") for s in sources)
    # The marker and the scratch are gone whatever the verdict.
    assert not marker.exists() and not (runs / "t" / "_canary").exists()
    assert not (runs / "t" / abx_benchmark.RUN_META_NAME).exists(), "refused before run-meta"

    # A clean canary lets the run through to `run_arms` - and says so on stderr.
    def clean_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        probes = _probes_of(argv[-1])
        return _completed(argv, _lines(UNREADABLE=probes) + f"{BWRAP} failed: no userns\n")

    def reached(*args: object, **kwargs: object) -> None:
        raise _Reached

    monkeypatch.setattr(abx_benchmark, "canary_runner", clean_runner)
    monkeypatch.setattr(abx_benchmark, "run_arms", reached)
    with pytest.raises(_Reached):
        _drive(tmp_path, monkeypatch)
    err = capsys.readouterr().err
    assert "canary: ok" in err and "bwrap" in err, err
    assert not marker.exists()

    # `--dry-run` skips the canary as it skips every other container check: nothing is started.
    def never(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise AssertionError("the canary ran under --dry-run")

    monkeypatch.setattr(abx_benchmark, "canary_runner", never)
    assert _drive(tmp_path, monkeypatch, "--dry-run") == 4

    # No container runtime: the canary cannot run and the contained arms could not either.
    monkeypatch.setattr(abx_benchmark, "canary_runner", never)
    assert _drive(tmp_path, monkeypatch, runtime=None) == EXIT_PREFLIGHT
    assert "runtime" in capsys.readouterr().err


# --- live -----------------------------------------------------------------------------------------


@pytest.mark.live
def test_live_the_canary_passes_on_this_box(tmp_path: Path) -> None:
    """The real canary against `arm_image(os.environ)`: every probe unreadable. Also prints the
    bwrap measurement - recorded, not asserted."""
    runtime = find_container_runtime()
    if not runtime:
        pytest.skip("no container runtime answers `images` on this box")
    image = arm_image(os.environ)
    # An image reference from the environment is one argument and never an option.
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*", image), image
    inspect = processes.run(
        [runtime, "image", "inspect", image],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if inspect.returncode != 0:
        pytest.skip(
            f"{image} is not built on this box (autonomous_agent/harness/arm_image/build.sh)"
        )

    run_dir = tmp_path / "run"
    marker = write_marker(run_dir.parent / f"{MARKER_PREFIX}live")
    mounts = canary_mounts(run_dir / "_canary")
    probes = host_probes(marker=marker, runs_root=run_dir.parent)
    verdict = run_canary(
        run_process,
        runtime=runtime,
        image=image,
        mounts=mounts,
        marker=marker,
        probes=probes,
        run_id="test-live",
    )
    print(f"note: {verdict.line()}")
    assert verdict.ok, verdict
    assert verdict.unreadable == probes and verdict.readable == () and verdict.missing == ()
    assert verdict.bwrap, "bwrap was measured inside the hardened container"
    assert verdict.bwrap == BWRAP_OK or verdict.bwrap.startswith("failed:"), verdict.bwrap


# --- the measurement is recorded and handed to the trials -----------------------------------------


def test_run_meta_records_the_inner_sandbox_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`inner_sandbox` in `run-meta.json` says what the canary measured - `ok`, or `unavailable:`
    with bubblewrap's reason - and the trials are launched with the matching flag."""
    import json as _json

    from autonomous_agent.harness.abx_harness import LorekeeperHealth

    def drive(bwrap_line: str) -> tuple[int, dict[str, object], list[dict[str, object]]]:
        task = register_sample_task(monkeypatch)
        corpus_dir = tmp_path / "corpus"
        (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
        runs = tmp_path / "runs"
        monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
        monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs)
        monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: "docker")
        ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
        monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)

        def clean_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
            probes = _probes_of(argv[-1])
            return _completed(argv, _lines(UNREADABLE=probes) + f"{BWRAP} {bwrap_line}\n")

        monkeypatch.setattr(abx_benchmark, "canary_runner", clean_runner)
        imds_closed(monkeypatch)  # the probes after the canary are faked, not real
        store_answering(monkeypatch)
        credential_preflight_with_fakes(monkeypatch)
        trials: list[dict[str, object]] = []

        def record_trial(*args: object, **kwargs: object) -> None:
            trials.append(dict(kwargs))
            raise _Reached

        monkeypatch.setattr(abx_benchmark, "run_trial", record_trial)
        code = abx_benchmark.main(
            [
                "--tasks",
                task.id,
                "--corpus",
                task.corpus,
                "--arm",
                "a",
                "--layout",
                "mono",
                "--skip-maven",
                "--run-id",
                "t",
                "--report",
                str(tmp_path / "r.md"),
            ]
        )
        meta = _json.loads((runs / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
        return code, meta, trials

    code, meta, trials = drive("failed: bwrap: No permissions to creating new namespace")
    measured = str(meta["inner_sandbox"])
    assert measured.startswith("unavailable: ") and "No permissions" in measured
    assert trials and trials[0]["inner_sandbox"] is False
    assert code != 0, "the trial raised, so the run is not a pass - the point here is the meta"

    code, meta, trials = drive("ok")
    assert meta["inner_sandbox"] == "ok"
    assert trials and trials[0]["inner_sandbox"] is True


def test_run_meta_names_the_inner_sandbox_decision_and_the_launch_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Beside the measured `inner_sandbox`, run-meta names the decision -
    `INNER_SANDBOX_DECLINED` for an unavailable reading, `not applicable` for `ok` - the launch
    line says the same, and the report's deviation list carries the sentence only for the
    unavailable reading."""
    import json as _json

    from autonomous_agent.harness.abx_harness import LorekeeperHealth

    def drive(bwrap_line: str) -> tuple[int, dict[str, object], str]:
        task = register_sample_task(monkeypatch)
        corpus_dir = tmp_path / "corpus"
        (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
        runs = tmp_path / "runs"
        monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
        monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs)
        monkeypatch.setattr(abx_benchmark, "find_container_runtime", lambda explicit=None: "docker")
        ok = LorekeeperHealth(True, "ok", 10, 47, 0.1)
        monkeypatch.setattr(abx_benchmark, "lorekeeper_health_check", lambda arms, **kw: ok)
        imds_closed(monkeypatch)

        def clean_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
            probes = _probes_of(argv[-1])
            return _completed(argv, _lines(UNREADABLE=probes) + f"{BWRAP} {bwrap_line}\n")

        monkeypatch.setattr(abx_benchmark, "canary_runner", clean_runner)
        store_answering(monkeypatch)  # faked, not real
        credential_preflight_with_fakes(monkeypatch)

        def stop(*args: object, **kwargs: object) -> None:
            raise _Reached

        monkeypatch.setattr(abx_benchmark, "run_trial", stop)
        capsys.readouterr()
        code = abx_benchmark.main(
            [
                "--tasks",
                task.id,
                "--corpus",
                task.corpus,
                "--arm",
                "a",
                "--layout",
                "mono",
                "--skip-maven",
                "--run-id",
                "t",
                "--report",
                str(tmp_path / "r.md"),
            ]
        )
        meta = _json.loads((runs / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
        return code, meta, capsys.readouterr().err

    _code, meta, err = drive("failed: bwrap: No permissions to creating new namespace")
    assert str(meta["inner_sandbox"]).startswith("unavailable: ")
    assert meta["inner_sandbox_decision"] == abx_benchmark.INNER_SANDBOX_DECLINED
    assert meta["inner_sandbox_decision"] == "declined 26/09/2026 - see .sdd/DESIGN.md Decisions"
    assert "inner sandbox: unavailable (declined 26/09/2026)" in err, err
    deviations = meta["deviations"]
    assert isinstance(deviations, list)
    assert abx_benchmark.INNER_SANDBOX_DECLINED_DEVIATION in deviations

    _code, meta, err = drive("ok")
    assert meta["inner_sandbox"] == "ok"
    assert meta["inner_sandbox_decision"] == "not applicable"
    assert "inner sandbox: ok" in err and "declined" not in err, err
    deviations = meta["deviations"]
    assert isinstance(deviations, list)
    assert abx_benchmark.INNER_SANDBOX_DECLINED_DEVIATION not in deviations
