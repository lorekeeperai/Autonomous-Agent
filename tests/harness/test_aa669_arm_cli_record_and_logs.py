"""The arm CLI verdict is in `run-meta.json`, AgentCore reads the version the deploy recorded, and
`client logs` keeps the orchestrator's own lines of the invocation.

The `arm cli` verdict is a record as well as a launch line; on AgentCore reading it costs no
throwaway arm session when the deploy recorded the version; and `client logs` does not filter the
harness's own lines on the invocation id, which they do not carry.
No AWS call here: every client is a fake.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import arm_provider
from autonomous_agent.harness.abx_harness import Gate
from autonomous_agent.harness.arm_run import (
    ARM_CLI_SOURCE_DEPLOY,
    ARM_CLI_SOURCE_SESSION,
    RUN_META_NAME,
    _write_run_meta,
    agentcore_arm_cli_version,
    arm_cli_record,
)
from autonomous_agent.harness.task import Task
from extensions.agentcore import client, constants
from extensions.agentcore import deploy as deploy_module
from extensions.agentcore.builders_runtime import runtime_environment
from extensions.agentcore.deploy_state import DeploymentState
from tests.harness.launch_support import SAMPLE_CORPUS
from tests.unit.test_agentcore_builders_runtime import _config, _runtime_arns
from tests.unit.test_agentcore_deploy_commands import _applied

MINIMUM = arm_provider.MIN_CLI_FOR_DEFAULT_MODEL
OLD = "2.1.1 (Claude Code)"
NEW = "99.0.0 (Claude Code)"
REPO = Path(__file__).resolve().parents[2]

# --- (i) the verdict in the record ----------------------------------------------------------------------


def test_the_record_holds_version_minimum_verdict_and_source() -> None:
    assert arm_provider.cli_record(NEW, source="s") == {
        "version": "99.0.0",
        "minimum": MINIMUM,
        "verdict": "ok",
        "source": "s",
    }
    assert arm_provider.cli_record(OLD, source="s")["verdict"] == "refused"
    unread = arm_provider.cli_record("", source="s")
    assert unread["version"] is None and unread["verdict"] == "not_judged"
    assert arm_provider.cli_record("", source="s", not_judged_refuses=True)["verdict"] == "refused"
    assert arm_provider.ARM_CLI_NOT_JUDGED_REFUSES is False, "the dated switch is not flipped here"
    # No agent arm: nothing was asked, and the record says so.
    none = arm_cli_record(["x"], NEW, source="s")
    assert none["verdict"] == "not_judged" and none["version"] is None
    assert "no agent arm" in str(none["source"])
    assert arm_cli_record(["a", "x"], NEW, source="s")["verdict"] == "ok"


def test_run_meta_carries_the_arm_cli(tmp_path: Path) -> None:
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    for name, record in (("with", arm_provider.cli_record(NEW, source="s")), ("bare", None)):
        run_dir = tmp_path / name
        run_dir.mkdir()
        _write_run_meta(
            run_dir,
            started_at=1.0,
            task=task,
            corpus=SAMPLE_CORPUS,
            gate=Gate(enabled=False),
            model=None,
            layout="mono",
            arms=("a",),
            timeouts={"a": 1},
            deviations=[],
            arm_cli=record,
        )
        meta = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["arm_cli"] == record


# --- (ii) AgentCore: the deploy's record, no session ----------------------------------------------------


class _Launcher:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.asked: list[str] = []

    def cli_version(self, run_id: str) -> str:
        self.asked.append(run_id)
        return self.answer


def test_the_recorded_version_needs_no_arm_session() -> None:
    launcher = _Launcher(OLD)
    env = {constants.ARM_CLI_VERSION_ENV: NEW}
    assert agentcore_arm_cli_version(env, launcher, "r") == (NEW, ARM_CLI_SOURCE_DEPLOY)
    assert launcher.asked == [], "no throwaway session when the record is there"
    # No record: the session path is the fallback.
    assert agentcore_arm_cli_version({}, launcher, "r") == (OLD, ARM_CLI_SOURCE_SESSION)
    assert launcher.asked == ["r"]

    class _Broken:
        def cli_version(self, run_id: str) -> str:
            raise RuntimeError("throttled")

    assert agentcore_arm_cli_version({}, _Broken(), "r") == ("", ARM_CLI_SOURCE_SESSION)


def test_the_orchestrators_environment_carries_the_recorded_version() -> None:
    config = _config()
    env = runtime_environment(
        "orchestrator", config, runtime_arns=_runtime_arns(), arm_cli_version=NEW
    )
    assert env[constants.ARM_CLI_VERSION_ENV] == NEW
    bare = runtime_environment("orchestrator", config, runtime_arns=_runtime_arns())
    assert constants.ARM_CLI_VERSION_ENV not in bare
    with pytest.raises(ValueError):
        runtime_environment("developer", config, arm_cli_version=NEW)


def test_the_build_labels_the_arm_image_and_the_deploy_reads_the_label() -> None:
    build = (REPO / "extensions" / "agentcore" / "images" / "build.sh").read_text(encoding="utf-8")
    assert f"--label {constants.ARM_CLI_LABEL}=" in build
    assert "claude --version" in build

    calls: list[list[str]] = []

    def run(argv: list[str], **kwargs: Any) -> Any:
        calls.append(argv)
        return type("P", (), {"returncode": 0, "stdout": f"{NEW}\n"})()

    assert deploy_module.run_docker_label("img:tag", run=run) == NEW
    assert calls[0][:2] == ["docker", "inspect"] and constants.ARM_CLI_LABEL in calls[0][3]

    def absent(argv: list[str], **kwargs: Any) -> Any:
        return type("P", (), {"returncode": 0, "stdout": "<no value>\n"})()

    def failing(argv: list[str], **kwargs: Any) -> Any:
        raise OSError("no docker")

    assert deploy_module.run_docker_label("img:tag", run=absent) == ""
    assert deploy_module.run_docker_label("img:tag", run=failing) == ""


def test_an_update_of_the_arm_records_the_version_and_reversions_the_orchestrator(
    tmp_path: Path,
) -> None:
    account, harness, deployer = _applied(tmp_path)
    deployer.inspector = lambda tag: NEW
    deployer.update(["arm"])
    state = DeploymentState.load(harness.state_path)
    assert state.get("images", "arm")["cli_version"] == NEW
    updates = [c for c in account.log if c.op == "update_agent_runtime"]
    environments = [c.kwargs.get("environmentVariables") or {} for c in updates]
    assert len(updates) == 2, "the arm, and the orchestrator for its environment"
    assert any(e.get(constants.ARM_CLI_VERSION_ENV) == NEW for e in environments)
    assert "arm CLI" in harness.text()
    # The same version again: the arm alone.
    account.log.clear()
    deployer.update(["arm"])
    assert len([c for c in account.log if c.op == "update_agent_runtime"]) == 1


# --- (iii) client logs ----------------------------------------------------------------------------------

ARN = "arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/aa_orchestrator-abc123"
ID = "aa-20261108T120000-" + "1" * 32
OTHER = "aa-20261108T110000-" + "2" * 32
STARTED = 1_794_139_200.0
FINISHED = STARTED + 600.0
OTEL = "otel-rt-logs"
MINE, THEIRS = "[runtime-logs]mine", "[runtime-logs]theirs"


class _Logs:
    """`filter_log_events` honouring the quoted-term pattern and `logStreamNames`."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events
        self.calls: list[dict[str, Any]] = []

    def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        pattern = kwargs.get("filterPattern")
        term = pattern.strip('"') if pattern else None
        streams = kwargs.get("logStreamNames")
        return {
            "events": [
                e
                for e in self.events
                if (term is None or term in e["message"])
                and (streams is None or e["logStreamName"] in streams)
            ]
        }

    def describe_log_streams(self, **kwargs: Any) -> dict[str, Any]:
        return {"logStreams": [{"logStreamName": OTEL}]}


def _events(rows: list[tuple[str, str]]) -> list[dict[str, Any]]:
    base = int(STARTED * 1000)
    return [
        {"timestamp": base + n * 1000, "message": m, "logStreamName": s, "eventId": str(n)}
        for n, (m, s) in enumerate(rows, start=1)
    ]


def _run(rows: list[tuple[str, str]], tmp_path: Path) -> tuple[_Logs, list[str], list[str]]:
    logs = _Logs(_events(rows))
    out_file, otel_file = tmp_path / "o.log", tmp_path / "o.jsonl"
    said: list[str] = []
    code = client.main(
        ["logs", "--invocation-id", ID, "--out", str(out_file), "--otel", str(otel_file)]
        + ["--runtime-arn", ARN],
        invoker=lambda payload, *, session_id: {
            "invocation_id": session_id,
            "started_at": STARTED,
            "finished_at": FINISHED,
        },
        logs_client=logs,
        out=said.append,
        env={},
        now=lambda: FINISHED,
    )
    assert code == client.EXIT_OK
    return logs, out_file.read_text(encoding="utf-8").splitlines(), said


def test_the_archive_keeps_the_harness_lines_that_carry_no_invocation_id(tmp_path: Path) -> None:
    rows = [
        (f'{{"message": "Async task started", "sessionId": "{ID}"}}', MINE),
        ("arm cli: ok - a version in the arm runtime", MINE),
        ("pricing: 3 rate cards from the price list", MINE),
        ("USAGE DISAGREEMENT: 2 tokens", MINE),
        (f'{{"message": "Async task started", "sessionId": "{OTHER}"}}', THEIRS),
        ("arm cli: ok - another invocation's line", THEIRS),
        ('{"attributes": {"aa.session_id": "' + ID + '"}}', OTEL),
        ('{"attributes": {"aa.session_id": "' + OTHER + '"}}', OTEL),
    ]
    logs, lines, said = _run(rows, tmp_path)
    assert len(lines) == 4, "the invocation's stream, whole"
    assert any("USAGE DISAGREEMENT" in line for line in lines)
    assert not any("another invocation" in line or OTHER in line for line in lines)
    assert logs.calls[0]["filterPattern"] == f'"{ID}"'
    assert logs.calls[1]["logStreamNames"] == [MINE] and "filterPattern" not in logs.calls[1]
    assert any("3 without the invocation id" in line and "stream" in line for line in said)
    # --otel stays filtered by the id.
    records = (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(records) == 1 and ID in records[0]


def test_without_a_stream_the_window_is_kept_less_other_invocations_lines(
    tmp_path: Path,
) -> None:
    rows = [
        ("pricing: 3 rate cards from the price list", MINE),
        (f"invocation {OTHER} started", THEIRS),
        ('{"attributes": {"aa.session_id": "' + OTHER + '"}}', OTEL),
    ]
    logs, lines, said = _run(rows, tmp_path)
    assert len(lines) == 1 and "pricing" in lines[0]
    assert "logStreamNames" not in logs.calls[1]
    assert any("window" in line for line in said)
