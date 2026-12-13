"""The launch flags the arm CLI knows are recorded at image build beside its version, and a place
that never answers for flags is refused after a stated date.

`images/build.sh` labels the arm image with every long option its `claude --help` names
(`aa.arm_cli_flags`), the deploy records the label (`deployment.json` `images.arm.cli_flags`) and
sets it on the orchestrator (`AA_AGENTCORE_ARM_CLI_FLAGS`), and the launch answers the flag check
from it - no throwaway arm session. A record without it is asked through a session. `not judged`
ends on `arm_container.ARM_CLI_FLAGS_NOT_JUDGED_UNTIL`: after that day a place that did not answer
for the flags is refused in three lines.
No AWS call, no docker call here: every client and runner is a fake.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import arm_container
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_container import (
    ARM_CLI_FLAGS_NOT_JUDGED_UNTIL,
    CONTEXT_BOUND_ENV,
    CONTEXT_BOUND_FLAG,
    cli_flags_line,
    cli_flags_record,
    cli_flags_refusal,
    flags_in_help,
    flags_not_judged_refuses,
)
from autonomous_agent.harness.arm_run import (
    ARM_CLI_FLAGS_SOURCE_DEPLOY,
    ARM_CLI_FLAGS_SOURCE_SESSION,
    agentcore_arm_cli_flags_known,
    arm_cli_flags_check,
)
from extensions.agentcore import constants
from extensions.agentcore import deploy as deploy_module
from extensions.agentcore.builders_runtime import runtime_environment
from extensions.agentcore.deploy_state import DeploymentState
from tests.unit.test_agentcore_builders_runtime import _config, _runtime_arns
from tests.unit.test_agentcore_deploy_commands import _applied

REPO = Path(__file__).resolve().parents[2]
FLAG = CONTEXT_BOUND_FLAG
RECORDED = f"--alpha {FLAG} --omega"
WITHOUT = "--alpha --omega"
NEW = "99.0.0 (Claude Code)"
HELP = (
    "Usage: tool [options] [prompt]\n\n"
    "Options:\n"
    f"  {FLAG} <auto|tokens>   Window size (see --alpha)\n"
    "  -a, --alpha            First\n"
    "  --omega=<n>            Last, not--an-option and -single\n"
)


class _Launcher:
    def __init__(self, known: tuple[str, ...] | None) -> None:
        self.known = known
        self.asked: list[tuple[str, tuple[str, ...]]] = []

    def cli_flags(self, run_id: str, flags: Sequence[str]) -> tuple[str, ...] | None:
        self.asked.append((run_id, tuple(flags)))
        return self.known


# --- the launch answers from the record ------------------------------------------------------------


def test_a_deploy_record_with_the_flags_answers_the_check_with_no_session() -> None:
    launcher = _Launcher(None)
    env = {constants.ARM_CLI_FLAGS_ENV: RECORDED}
    known, source = agentcore_arm_cli_flags_known(env, launcher, "r")
    assert (known, source) == ((FLAG,), ARM_CLI_FLAGS_SOURCE_DEPLOY)
    assert launcher.asked == [], "no throwaway session when the record holds the flags"
    line, refusal, record = arm_cli_flags_check(
        ["a", "b", "x"], env, known, where="w", source=source
    )
    assert line.startswith("arm cli flags: ok") and refusal is None
    assert record == {"asked": [FLAG], "known": [FLAG], "verdict": "ok", "source": source}
    assert "deploy record" in source and constants.ARM_CLI_FLAGS_ENV in source
    # A record that does not name the flag is an answer too: refused, still with no session.
    known, source = agentcore_arm_cli_flags_known(
        {constants.ARM_CLI_FLAGS_ENV: WITHOUT}, launcher, "r"
    )
    assert (known, source) == ((), ARM_CLI_FLAGS_SOURCE_DEPLOY) and launcher.asked == []
    line, refusal, record = arm_cli_flags_check(["b"], {}, known, where="w", source=source)
    assert "REFUSED" in line and refusal is not None and record["verdict"] == "refused"


def test_a_record_without_the_flags_is_asked_of_the_runtime_as_before() -> None:
    launcher = _Launcher((FLAG,))
    for env in ({}, {constants.ARM_CLI_FLAGS_ENV: "  "}, {constants.ARM_CLI_VERSION_ENV: NEW}):
        launcher.asked.clear()
        assert agentcore_arm_cli_flags_known(env, launcher, "r") == (
            (FLAG,),
            ARM_CLI_FLAGS_SOURCE_SESSION,
        )
        assert launcher.asked == [("r", (FLAG,))]
    # A runtime that does not answer for flags, a launcher without the probe: not read.
    assert agentcore_arm_cli_flags_known({}, _Launcher(None), "r") == (
        None,
        ARM_CLI_FLAGS_SOURCE_SESSION,
    )
    assert agentcore_arm_cli_flags_known({}, object(), "r")[0] is None


def test_nothing_is_read_or_asked_when_the_launch_passes_no_such_flag() -> None:
    launcher = _Launcher((FLAG,))
    off = {CONTEXT_BOUND_ENV: "off", constants.ARM_CLI_FLAGS_ENV: RECORDED}
    assert agentcore_arm_cli_flags_known(off, launcher, "r")[0] is None
    assert launcher.asked == []


def test_the_hosted_launch_reads_the_record_before_it_asks_the_runtime() -> None:
    source = inspect.getsource(abx_benchmark._run_task)
    assert "agentcore_arm_cli_flags_known(" in source
    assert "agentcore_arm_cli_flags(os.environ" not in source
    known = inspect.getsource(agentcore_arm_cli_flags_known)
    assert known.index("ARM_CLI_FLAGS_ENV") < known.index("agentcore_arm_cli_flags(")


# --- the build records, the deploy carries ---------------------------------------------------------


def _build_sh() -> str:
    return (REPO / "extensions" / "agentcore" / "images" / "build.sh").read_text(encoding="utf-8")


def test_the_build_labels_the_arm_image_with_the_flags_of_its_help() -> None:
    build = _build_sh()
    assert f"--label {constants.ARM_CLI_FLAGS_LABEL}=" in build
    assert "claude --help" in build
    # The smoke of the built image compares the label with the image's own answer, as for the version.
    smoke = build.split("smoke_cli() {")[1].split("\n}\n")[0]
    assert constants.ARM_CLI_FLAGS_LABEL in smoke and "claude --help" in smoke


def test_the_builds_extraction_names_every_long_option_of_a_help() -> None:
    function = re.search(r"^flags_of_help\(\) \{\n.*?^\}\n", _build_sh(), re.DOTALL | re.MULTILINE)
    assert function is not None, "build.sh defines flags_of_help"
    proc = processes.run(
        ["bash", "-c", function.group(0) + "flags_of_help"],
        input=HELP,
        capture_output=True,
        text=True,
        check=True,
    )
    recorded = proc.stdout.strip()
    assert recorded.split() == sorted({"--alpha", FLAG, "--omega", "--an-option"})
    assert "\n" not in recorded, "one line: a label, an environment value"
    # The launch reads the recorded line with the rule it reads a help with.
    for flag in (FLAG, "--alpha", "--omega", "--absent", "--alph", "--an"):
        assert flags_in_help(recorded, [flag]) == flags_in_help(HELP, [flag]), flag
    # A help that could not be read records nothing.
    empty = processes.run(
        ["bash", "-c", function.group(0) + "flags_of_help"],
        input="",
        capture_output=True,
        text=True,
        check=True,
    )
    assert empty.stdout.strip() == ""


def test_the_deploy_reads_the_flags_label() -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> Any:
        calls.append(argv)
        return type("P", (), {"returncode": 0, "stdout": f"{RECORDED}\n"})()

    assert deploy_module.run_docker_flags_label("img:tag", run=run) == RECORDED
    assert calls[0][:2] == ["docker", "inspect"] and constants.ARM_CLI_FLAGS_LABEL in calls[0][3]

    def absent(argv: list[str], **kwargs: Any) -> Any:
        return type("P", (), {"returncode": 0, "stdout": "<no value>\n"})()

    assert deploy_module.run_docker_flags_label("img:tag", run=absent) == ""
    # The version's reader still reads the version's label.
    deploy_module.run_docker_label("img:tag", run=run)
    assert constants.ARM_CLI_LABEL in calls[-1][3]
    assert constants.ARM_CLI_FLAGS_LABEL not in calls[-1][3]


def test_the_orchestrators_environment_carries_the_recorded_flags() -> None:
    config = _config()
    env = runtime_environment(
        "orchestrator", config, runtime_arns=_runtime_arns(), arm_cli_flags=RECORDED
    )
    assert env[constants.ARM_CLI_FLAGS_ENV] == RECORDED
    bare = runtime_environment("orchestrator", config, runtime_arns=_runtime_arns())
    assert constants.ARM_CLI_FLAGS_ENV not in bare
    with pytest.raises(ValueError):
        runtime_environment("developer", config, arm_cli_flags=RECORDED)


def test_an_update_of_the_arm_records_the_flags_and_reversions_the_orchestrator(
    tmp_path: Path,
) -> None:
    account, harness, deployer = _applied(tmp_path)
    deployer.inspector = lambda tag: NEW
    deployer.update(["arm"])
    account.log.clear()
    # The same CLI version, now with a flags label: the orchestrator gets the flags.
    deployer.flags_inspector = lambda tag: RECORDED
    deployer.update(["arm"])
    state = DeploymentState.load(harness.state_path)
    assert state.get("images", "arm")["cli_flags"] == RECORDED
    assert state.get("images", "arm")["cli_version"] == NEW
    updates = [c for c in account.log if c.op == "update_agent_runtime"]
    environments = [c.kwargs.get("environmentVariables") or {} for c in updates]
    assert len(updates) == 2, "the arm, and the orchestrator for its environment"
    assert any(e.get(constants.ARM_CLI_FLAGS_ENV) == RECORDED for e in environments)
    # The same flags again: the arm alone.
    account.log.clear()
    deployer.update(["arm"])
    assert len([c for c in account.log if c.op == "update_agent_runtime"]) == 1
    # An image with no flags label keeps no flags of the image before it: the launch asks again.
    deployer.flags_inspector = lambda tag: ""
    deployer.update(["arm"])
    assert "cli_flags" not in DeploymentState.load(harness.state_path).get("images", "arm")


# --- the dated switch ------------------------------------------------------------------------------


def test_the_switch_is_a_stated_day_and_says_when_and_why(monkeypatch: pytest.MonkeyPatch) -> None:
    # The day as the module states it (the root conftest moves it far ahead for every test).
    monkeypatch.setattr(
        arm_container, "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL", ARM_CLI_FLAGS_NOT_JUDGED_UNTIL
    )
    assert isinstance(ARM_CLI_FLAGS_NOT_JUDGED_UNTIL, date)
    assert date(2026, 11, 12) < ARM_CLI_FLAGS_NOT_JUDGED_UNTIL < date.max
    source = inspect.getsource(arm_container)
    comment = source.split("ARM_CLI_FLAGS_NOT_JUDGED_UNTIL = ")[0].rsplit("\n\n", 1)[-1]
    assert "preflight" in comment
    day = timedelta(days=1)
    assert flags_not_judged_refuses(ARM_CLI_FLAGS_NOT_JUDGED_UNTIL - day) is False
    assert flags_not_judged_refuses(ARM_CLI_FLAGS_NOT_JUDGED_UNTIL) is False, "the day itself"
    assert flags_not_judged_refuses(ARM_CLI_FLAGS_NOT_JUDGED_UNTIL + day) is True


def test_until_the_day_no_answer_is_not_judged_and_the_run_goes_on() -> None:
    line, refusal, record = arm_cli_flags_check(
        ["a", "x"], {}, None, where="the arm runtime", source="s", not_judged_refuses=False
    )
    assert refusal is None and record["verdict"] == "not_judged"
    assert line == (
        f"arm cli flags: not judged - the arm runtime did not answer for {FLAG}; "
        "recorded, not refused"
    )
    assert cli_flags_refusal([FLAG], None, where="w", not_judged_refuses=False) is None


def test_after_the_day_no_answer_is_refused_in_three_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(arm_container, "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL", date.min)
    line, refusal, record = arm_cli_flags_check(
        ["b"], {}, None, where="the arm runtime", source="s"
    )
    assert line == f"arm cli flags: REFUSED - the arm runtime did not answer for {FLAG}"
    assert refusal is not None and record["verdict"] == "refused" and record["known"] is None
    lines = refusal.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("arm cli flags: REFUSED - the arm runtime did not answer for")
    assert "first command" in lines[1]
    assert "redeploy" in lines[2] and "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL" in lines[2]
    assert f"{CONTEXT_BOUND_ENV}=off" in lines[2]
    # An answer is judged, and a launch that passes no such flag asks nothing.
    assert arm_cli_flags_check(["b"], {}, [FLAG], where="w", source="s")[1] is None
    missing = arm_cli_flags_check(["b"], {}, [], where="w", source="s")[1]
    assert missing is not None and "does not know" in missing
    assert arm_cli_flags_check(["x"], {}, None, where="w", source="s")[:2] == ("", None)
    off = {CONTEXT_BOUND_ENV: "off"}
    assert arm_cli_flags_check(["b"], off, None, where="w", source="s")[:2] == ("", None)
    # The explicit argument wins over the day.
    assert cli_flags_refusal([FLAG], None, where="w", not_judged_refuses=False) is None
    assert "not judged" in cli_flags_line([FLAG], None, where="w", not_judged_refuses=False)
    assert (
        cli_flags_record([FLAG], None, source="s", not_judged_refuses=False)["verdict"]
        == "not_judged"
    )


def test_the_suite_does_not_turn_on_the_calendar() -> None:
    """The root conftest pins the day far ahead for every test, so a stubbed launch whose fake
    answers for no flag is not refused once the stated day has passed."""
    assert arm_container.ARM_CLI_FLAGS_NOT_JUDGED_UNTIL == date.max
    assert flags_not_judged_refuses() is False
    assert cli_flags_refusal([FLAG], None, where="w") is None
    conftest = (REPO / "conftest.py").read_text(encoding="utf-8")
    assert "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL" in conftest
