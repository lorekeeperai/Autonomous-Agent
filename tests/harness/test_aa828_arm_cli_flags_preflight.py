"""The arm-CLI preflight refuses a launch whose flags the CLI in the image does not know.

The version check reads only what the default model needs. A launch flag that depends on a CLI
feature - the context bound's - and that the image's CLI lacks would end every agent arm at its
first command, after the gate and the pipeline arm have been paid for. The zero-cost preflight
that reads the version (the canary's container; on the hosted backend one throwaway `preflight`
session of the arm runtime) also reads `claude --help` for each such flag the launch will pass and
refuses before any trial, the flag and the remedy named. With the bound off nothing is asked.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_canary import (
    BWRAP,
    CLI,
    CLI_FLAG,
    CLI_HELP,
    UNREADABLE,
    canary_command,
    parse_verdict,
)
from autonomous_agent.harness.arm_container import (
    CONTEXT_BOUND_ENV,
    CONTEXT_BOUND_FLAG,
    cli_flags_line,
    cli_flags_record,
    cli_flags_refusal,
    flags_in_help,
    launch_cli_flags,
)
from autonomous_agent.harness.arm_run import (
    EXIT_PREFLIGHT,
    agentcore_arm_cli_flags,
    arm_cli_flags_check,
)
from extensions.agentcore import arm_server
from extensions.agentcore.arm_launch import ArmLauncher
from tests.harness.test_arm_canary import _completed, _drive, _lines, _probes_of, _Reached

NEW = "99.0.0 (Claude Code)"
ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_arm-abcdefghij"
FLAG = "--some-feature"
HELP_WITH = f"Options:\n  -p, --print      Print\n  {FLAG} <n>   A feature (1-9)\n  --other\n"
HELP_WITHOUT = "Options:\n  -p, --print      Print\n  --some-feature-else <n>   Another\n"


# --- which flags a launch passes, and what a help text knows ------------------------------------------


def test_the_launch_names_the_context_bound_flag_only_when_the_bound_is_on() -> None:
    assert launch_cli_flags({}) == (CONTEXT_BOUND_FLAG,)
    assert launch_cli_flags({CONTEXT_BOUND_ENV: "150k"}) == (CONTEXT_BOUND_FLAG,)
    assert launch_cli_flags({CONTEXT_BOUND_ENV: "off"}) == ()
    # A value the bound's own check refuses is that check's refusal, not a flag to ask about.
    assert launch_cli_flags({CONTEXT_BOUND_ENV: "nonsense"}) == ()


def test_a_flag_is_known_when_the_help_text_names_it_as_a_whole_word() -> None:
    assert flags_in_help(HELP_WITH, [FLAG, "--absent"]) == (FLAG,)
    assert flags_in_help(HELP_WITHOUT, [FLAG]) == ()
    assert flags_in_help(f"  {FLAG}=<n>\n", [FLAG]) == (FLAG,)
    assert flags_in_help(f"  -x, {FLAG}\n", [FLAG]) == (FLAG,)
    assert flags_in_help("", [FLAG]) == ()
    # The arm server's copy of the rule (the arm image carries no harness code) reads alike.
    for text in (HELP_WITH, HELP_WITHOUT, f"  {FLAG}=<n>\n", ""):
        assert tuple(arm_server.flags_in_help(text, [FLAG, "--other"])) == flags_in_help(
            text, [FLAG, "--other"]
        )


def test_a_missing_flag_is_refused_by_name_with_both_remedies() -> None:
    refusal = cli_flags_refusal([CONTEXT_BOUND_FLAG], [], where="the arm image `img`")
    assert refusal is not None
    lines = refusal.splitlines()
    assert len(lines) == 3
    assert CONTEXT_BOUND_FLAG in lines[0] and "the arm image `img`" in lines[0]
    assert "REFUSED" in lines[0] and "before" in lines[1]
    assert f"{CONTEXT_BOUND_ENV}=off" in lines[2] and "--agent-context-bound off" in lines[2]
    assert "rebuild the arm image" in lines[2]
    assert "REFUSED" in cli_flags_line([CONTEXT_BOUND_FLAG], [], where="w")
    # Known, nothing asked, or a help that was not read: no refusal, and the line says which.
    assert cli_flags_refusal([FLAG], [FLAG], where="w") is None
    assert "ok" in cli_flags_line([FLAG], [FLAG], where="w") and FLAG in cli_flags_line(
        [FLAG], [FLAG], where="w"
    )
    assert (
        cli_flags_refusal([], None, where="w") is None and cli_flags_line([], None, where="w") == ""
    )
    assert cli_flags_refusal([FLAG], None, where="w") is None
    assert "not judged" in cli_flags_line([FLAG], None, where="w")


def test_the_record_says_what_was_asked_and_what_was_found() -> None:
    assert cli_flags_record([FLAG], [FLAG], source="s") == {
        "asked": [FLAG],
        "known": [FLAG],
        "verdict": "ok",
        "source": "s",
    }
    assert cli_flags_record([FLAG], [], source="s")["verdict"] == "refused"
    assert cli_flags_record([FLAG], None, source="s") == {
        "asked": [FLAG],
        "known": None,
        "verdict": "not_judged",
        "source": "s",
    }
    assert cli_flags_record([], None, source="s")["verdict"] == "not_asked"


# --- the canary's container reads the help ---------------------------------------------------------------


def test_the_canary_asks_the_help_only_for_the_flags_it_is_given() -> None:
    assert "--help" not in canary_command(["/a"])
    script = canary_command(["/a"], flags=[FLAG])
    assert "claude --help" in script and FLAG in script
    assert script.startswith(canary_command(["/a"]))
    head = f"{UNREADABLE} /a\n{BWRAP} ok\n{CLI} {NEW}\n"
    known = parse_verdict(head + f"{CLI_HELP} ok\n{CLI_FLAG} {FLAG}\n", ["/a"])
    assert known.ok and known.cli_flags == (FLAG,)
    assert parse_verdict(head + f"{CLI_HELP} ok\n", ["/a"]).cli_flags == ()
    # No help line (an older script, a CLI that printed nothing): not read, the verdict unmoved.
    silent = parse_verdict(head, ["/a"])
    assert silent.ok and silent.cli_flags is None


def test_the_canary_script_finds_a_flag_in_a_real_shell(tmp_path: Path) -> None:
    """The script's help section run under `sh` against a stand-in `claude` on the PATH."""
    fake = tmp_path / "claude"
    fake.write_text(f"#!/bin/sh\ncat <<'EOF'\n{HELP_WITH}EOF\n", encoding="utf-8")
    fake.chmod(0o755)
    section = canary_command([], flags=[FLAG, "--absent", "--other"])
    proc = processes.run(
        ["sh", "-c", section],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
    )
    assert proc.returncode == 0
    assert parse_verdict(proc.stdout).cli_flags == (FLAG, "--other")
    fake.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    proc = processes.run(
        ["sh", "-c", section],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
    )
    assert proc.returncode == 0 and parse_verdict(proc.stdout).cli_flags is None


# --- the launch -----------------------------------------------------------------------------------------


def test_the_check_runs_only_for_an_agent_arm_and_a_flag() -> None:
    assert arm_cli_flags_check(["x"], {}, [], where="w", source="s")[:2] == ("", None)
    off = {CONTEXT_BOUND_ENV: "off"}
    line, refusal, record = arm_cli_flags_check(["a", "x"], off, [], where="w", source="s")
    assert (line, refusal) == ("", None) and record["verdict"] == "not_asked"
    line, refusal, record = arm_cli_flags_check(["a", "x"], {}, [], where="w", source="s")
    assert "REFUSED" in line and refusal is not None and CONTEXT_BOUND_FLAG in refusal
    assert record["verdict"] == "refused"
    line, refusal, record = arm_cli_flags_check(
        ["b"], {}, [CONTEXT_BOUND_FLAG], where="w", source="s"
    )
    assert "ok" in line and refusal is None and record["verdict"] == "ok"


def _runner(seen: list[str], *help_lines: str) -> Any:
    def runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(argv[-1])
        probes = _probes_of(argv[-1])
        tail = "".join(f"{line}\n" for line in help_lines)
        return _completed(
            argv, _lines(UNREADABLE=probes) + f"{BWRAP} failed: no userns\n{CLI} {NEW}\n" + tail
        )

    return runner


def test_a_cli_without_the_bounds_flag_refuses_the_run_before_any_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(CONTEXT_BOUND_ENV, raising=False)
    seen: list[str] = []
    monkeypatch.setattr(abx_benchmark, "canary_runner", _runner(seen, f"{CLI_HELP} ok"))
    assert _drive(tmp_path, monkeypatch) == EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "arm cli flags: REFUSED" in err and CONTEXT_BOUND_FLAG in err
    assert f"{CONTEXT_BOUND_ENV}=off" in err and "rebuild the arm image" in err
    assert "claude --help" in seen[-1]
    assert not (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).exists()

    def reached(*args: object, **kwargs: object) -> None:
        raise _Reached

    monkeypatch.setattr(abx_benchmark, "run_arms", reached)
    # The same image with the bound off: nothing is asked and the launch goes on.
    with pytest.raises(_Reached):
        _drive(tmp_path, monkeypatch, "--agent-context-bound", "off")
    assert "--help" not in seen[-1]
    assert "arm cli flags" not in capsys.readouterr().err
    # A CLI that knows the flag: the launch goes on, and the line says so.
    monkeypatch.setattr(
        abx_benchmark,
        "canary_runner",
        _runner(seen, f"{CLI_HELP} ok", f"{CLI_FLAG} {CONTEXT_BOUND_FLAG}"),
    )
    with pytest.raises(_Reached):
        _drive(tmp_path, monkeypatch)
    assert f"arm cli flags: ok - {CONTEXT_BOUND_FLAG}" in capsys.readouterr().err


# --- the hosted backend: the arm runtime's own CLI ------------------------------------------------------


class _Client:
    def __init__(self, answer: Mapping[str, Any] | Exception) -> None:
        self.answer = answer
        self.invokes: list[tuple[str, dict[str, Any]]] = []
        self.stops: list[str] = []

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        self.invokes.append((session_id, dict(payload)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        self.stops.append(session_id)


def test_the_arm_server_answers_which_of_the_asked_flags_its_cli_knows() -> None:
    state = arm_server.ServerState(app=None)  # type: ignore[arg-type]
    answer = arm_server.handle_invocation(
        {"action": "preflight", "flags": [FLAG, "--absent"]},
        None,
        state=state,
        cli_version=lambda: NEW,
        cli_help=lambda: HELP_WITH,
    )
    assert answer == {"cli_version": NEW, "cli_flags": [FLAG]}
    # A help that could not be read is no answer about flags; no flags asked, no help read.
    unread = arm_server.handle_invocation(
        {"action": "preflight", "flags": [FLAG]},
        None,
        state=state,
        cli_version=lambda: NEW,
        cli_help=lambda: "",
    )
    assert unread == {"cli_version": NEW}

    def never() -> str:
        raise AssertionError("the help was read")

    plain = arm_server.handle_invocation(
        {"action": "preflight"}, None, state=state, cli_version=lambda: NEW, cli_help=never
    )
    assert plain == {"cli_version": NEW}
    assert arm_server.read_cli_help(["definitely-not-a-command-aa828", "--help"]) == ""
    assert arm_server.read_cli_help(["sh", "-c", "echo one; echo two"]) == "one\ntwo\n"


def test_the_launcher_asks_the_arm_runtime_for_the_flags_and_stops_the_session() -> None:
    client = _Client({"cli_version": NEW, "cli_flags": [FLAG]})
    launcher = ArmLauncher(client, ARN)
    assert launcher.cli_flags("benchmark-t-01012027T0000", [FLAG, "--absent"]) == (FLAG,)
    ((session_id, payload),) = client.invokes
    assert payload == {"action": "preflight", "flags": [FLAG, "--absent"]}
    assert client.stops == [session_id]
    # An arm server without the answer, or a call that fails: not read, never raised.
    assert ArmLauncher(_Client({"cli_version": NEW}), ARN).cli_flags("r", [FLAG]) is None
    assert ArmLauncher(_Client(RuntimeError("throttled")), ARN).cli_flags("r", [FLAG]) is None


def test_the_hosted_launch_asks_the_runtime_only_when_a_flag_will_be_passed() -> None:
    class _Launcher:
        def __init__(self) -> None:
            self.asked: list[tuple[str, tuple[str, ...]]] = []

        def cli_flags(self, run_id: str, flags: Sequence[str]) -> tuple[str, ...] | None:
            self.asked.append((run_id, tuple(flags)))
            return ()

    launcher = _Launcher()
    assert agentcore_arm_cli_flags({CONTEXT_BOUND_ENV: "off"}, launcher, "r") is None
    assert launcher.asked == []
    assert agentcore_arm_cli_flags({}, launcher, "r") == ()
    assert launcher.asked == [("r", (CONTEXT_BOUND_FLAG,))]
    # A launcher without the probe, or one that raises: not read.
    assert agentcore_arm_cli_flags({}, object(), "r") is None

    class _Broken:
        def cli_flags(self, run_id: str, flags: Sequence[str]) -> tuple[str, ...] | None:
            raise RuntimeError("no session")

    assert agentcore_arm_cli_flags({}, _Broken(), "r") is None


def test_both_backends_hand_the_flags_refusal_to_the_preflight_exit() -> None:
    """Each call site of `arm_cli_flags_check` returns `EXIT_PREFLIGHT` on its refusal."""
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    calls = source.split("flags_text, flags_refused, arm_cli_flags_note = arm_cli_flags_check(")[1:]
    assert len(calls) == 2
    for call in calls:
        head = call[:900]
        assert "if flags_refused:" in head and "return EXIT_PREFLIGHT" in head
