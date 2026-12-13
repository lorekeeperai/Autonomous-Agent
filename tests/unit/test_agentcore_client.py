"""The operator's
client, `python -m extensions.agentcore.client`.

The client is the one thing an operator types to drive the orchestrator runtime: `run` and `abx` start a
flow (`--wait` polls `status` until a terminal state), `status`/`report`/`cancel`/`list` read or end
one, `publish-config` ships a configuration directory. Every command prints the invocation_id first -
the orchestrator session's `runtimeSessionId`, generated here when the operator gives none - so a
script can read it from the first line whatever happens next. The data plane is behind the `Invoker`
protocol; these tests drive `main` with a fake and never call AWS. `boto3_invoker` is checked for the
exact call shape over a fake `boto3` module.
"""

from __future__ import annotations

import io
import json
import re
import sys
import types
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV, describe_baseline
from extensions.agentcore import client
from extensions.agentcore.constants import (
    ACTION_ABX,
    ACTION_CANCEL,
    ACTION_LIST,
    ACTION_PUBLISH_CONFIG,
    ACTION_REPORT,
    ACTION_RUN,
    ACTION_STATUS,
    ACTIONS,
    RUNTIME_ARN_ENV_PREFIX,
    SESSION_ID_MIN,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_RUNNING,
    runtime_arn_env,
)
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task

ROOT = Path(__file__).resolve().parents[2]
ARN = "arn:aws:bedrock-agentcore:eu-west-1:123456789012:runtime/aa_orchestrator-abc123"
ID = "aa-20261025T170900-" + "0" * 32
CHARSET = re.compile(r"^[A-Za-z0-9_-]+$")
# "arm": an arm run from a typed prompt.
SUBCOMMANDS = ("run", "abx", "arm", "status", "report", "cancel", "list", "publish-config")
#: The registered task and corpus an `abx` launch of these tests names.
TASK_ID = SAMPLE_TASK.id
CORPUS = SAMPLE_TASK.corpus


@pytest.fixture(autouse=True)
def _sample_task(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


class FakeInvoker:
    """Records every `(payload, session_id)` and answers from a queue, the id echoed as the server does."""

    def __init__(self, *answers: Mapping[str, Any]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[dict[str, Any], str]] = []

    def __call__(self, payload: Mapping[str, Any], *, session_id: str) -> Mapping[str, Any]:
        self.calls.append((dict(payload), session_id))
        answer = self.answers.pop(0) if self.answers else {}
        return {"invocation_id": session_id, **answer}

    def payloads(self, action: str) -> list[dict[str, Any]]:
        return [payload for payload, _ in self.calls if payload.get("action") == action]


def _main(argv: list[str], invoker: FakeInvoker, **kwargs: Any) -> tuple[int, list[str]]:
    lines: list[str] = []
    kwargs.setdefault("env", {})
    kwargs.setdefault("sleep", lambda _s: None)
    code = client.main([*argv, "--runtime-arn", ARN], invoker=invoker, out=lines.append, **kwargs)
    return code, lines


# --- the invocation id -------------------------------------------------------------------------


def test_invocation_id_shape() -> None:
    generated = client.new_invocation_id()
    assert len(generated) >= SESSION_ID_MIN
    assert CHARSET.match(generated), generated
    assert generated.startswith("aa-")
    assert generated != client.new_invocation_id(), "two ids in a row must differ"
    # Deterministic when both parts are given: `aa-<YYYYMMDDTHHMMSS>-<uuid4 hex>`.
    fixed = client.new_invocation_id(now=datetime(2026, 10, 25, 17, 9, tzinfo=UTC), token="f" * 32)
    assert fixed == "aa-20261025T170900-" + "f" * 32
    # A caller-supplied token that leaves the id short or outside the charset is refused by name.
    with pytest.raises(ValueError, match=str(SESSION_ID_MIN)):
        client.new_invocation_id(None, "short")
    with pytest.raises(ValueError, match="A-Za-z0-9_-"):
        client.new_invocation_id(token="x" * 20 + "/" + "y" * 20)
    # The same check guards an operator's `--invocation-id`.
    client.validate_invocation_id(ID)
    with pytest.raises(ValueError):
        client.validate_invocation_id("aa-too-short")


# --- run ----------------------------------------------------------------------------------------


def test_run_prints_the_invocation_id_first_and_sends_the_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    validated: list[dict[str, Any]] = []
    monkeypatch.setattr(client, "validate_overrides", lambda doc: validated.append(dict(doc)))
    overrides = tmp_path / "overrides.json"
    document = {"settings": {"fan_out_developers": True}, "models": {"developer": {"id": "m"}}}
    overrides.write_text(json.dumps(document), encoding="utf-8")

    fake = FakeInvoker({"run_id": "run-1", "status": "accepted"})
    code, lines = _main(
        [
            "run",
            "--requirements",
            "Build the thing",
            "--overrides",
            str(overrides),
            "--invocation-id",
            ID,
        ],
        fake,
    )
    assert code == 0
    assert lines[0] == ID, lines
    assert fake.calls == [
        ({"action": ACTION_RUN, "requirements": "Build the thing", "overrides": document}, ID)
    ]
    assert validated == [document], "the document is validated before anything is sent"
    # The accepted answer follows the id, as JSON, so the run_id is on the terminal too.
    answer = json.loads("\n".join(lines[1:]))
    assert answer["run_id"] == "run-1" and answer["invocation_id"] == ID

    # `@file` reads the requirements from disk; a generated id is printed first and is the session id.
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Requirements — from a file\n", encoding="utf-8")
    fake = FakeInvoker({"run_id": "run-2", "status": "accepted"})
    code, lines = _main(["run", "--requirements", f"@{prompt}"], fake)
    assert code == 0
    (payload, session_id), *_ = fake.calls
    assert (
        lines[0] == session_id and CHARSET.match(session_id) and len(session_id) >= SESSION_ID_MIN
    )
    assert payload == {
        "action": ACTION_RUN,
        "requirements": "Requirements — from a file\n",
        "overrides": {},
    }

    # A refused answer (no `accepted`) is exit 1, the id still first.
    fake = FakeInvoker({"error": "budget_over_lifetime"})
    code, lines = _main(["run", "--requirements", "x", "--invocation-id", ID], fake)
    assert code == 1 and lines[0] == ID


# --- --wait -------------------------------------------------------------------------------------


def test_wait_polls_until_terminal() -> None:
    sleeps: list[float] = []
    fake = FakeInvoker(
        {"run_id": "run-1", "status": "accepted"},
        {"state": STATE_RUNNING, "stage": "business"},
        {"state": STATE_RUNNING, "stage": "architect_design"},
        {"state": STATE_COMPLETED, "report_path": "/mnt/aa/runs/run-1/status.md"},
    )
    code, lines = _main(
        ["run", "--requirements", "x", "--invocation-id", ID, "--wait", "--poll", "5"],
        fake,
        sleep=sleeps.append,
    )
    assert code == 0
    assert lines[0] == ID
    statuses = fake.payloads(ACTION_STATUS)
    assert statuses == [{"action": ACTION_STATUS}] * 3, "three polls, then the terminal state"
    assert all(session_id == ID for _, session_id in fake.calls)
    assert sleeps == [5.0, 5.0, 5.0]
    assert any(STATE_COMPLETED in line for line in lines[1:])

    # `failed` is terminal too, and exit 1.
    fake = FakeInvoker(
        {"run_id": "run-2", "status": "accepted"},
        {"state": STATE_FAILED, "halt_reason": "tasks_rejected"},
    )
    code, lines = _main(
        # A payload's task id must be a registered one.
        ["abx", "--tasks", TASK_ID, "--corpus", CORPUS, "--invocation-id", ID, "--wait"],
        fake,
        sleep=sleeps.append,
    )
    assert code == 1
    assert len(fake.payloads(ACTION_STATUS)) == 1
    assert sleeps[-1] == float(client.DEFAULT_POLL_S), "the default poll interval is 30 s"


# --- the other subcommands ----------------------------------------------------------------------


def test_abx_status_report_cancel_list_publish_config(tmp_path: Path) -> None:
    fake = FakeInvoker({"run_id": "run-3", "status": "accepted"})
    code, lines = _main(
        ["abx", "--arm", "A+B+X", "--tasks", "t1,t2", "--corpus", CORPUS, "--invocation-id", ID],
        fake,
    )
    assert code == 0 and lines[0] == ID
    # The payload carries the corpus `--corpus` names, as `corpus` and `overrides.harness.corpus`.
    assert fake.calls == [
        (
            {
                "action": ACTION_ABX,
                "arm": "A+B+X",
                "tasks": ["t1", "t2"],
                "corpus": CORPUS,
                "overrides": {"harness": {"corpus": CORPUS}},
            },
            ID,
        )
    ]

    status = {"state": STATE_RUNNING, "stage": "developer", "arms": {"A": {"state": "running"}}}
    fake = FakeInvoker(status)
    code, lines = _main(["status", "--invocation-id", ID], fake)
    assert code == 0 and lines[0] == ID
    assert fake.calls == [({"action": ACTION_STATUS}, ID)]
    assert json.loads("\n".join(lines[1:])) == {"invocation_id": ID, **status}

    fake = FakeInvoker(
        {"report": "# Run report\n\nall good\n", "report_path": "/mnt/aa/x/status.md"}
    )
    code, lines = _main(["report", "--invocation-id", ID], fake)
    assert code == 0 and lines[0] == ID
    assert fake.calls == [({"action": ACTION_REPORT}, ID)]
    assert "\n".join(lines[1:]).strip() == "# Run report\n\nall good", "report is printed as text"

    fake = FakeInvoker({"state": "cancelled"})
    code, lines = _main(["cancel", "--invocation-id", ID], fake)
    assert code == 0 and lines[0] == ID
    assert fake.calls == [({"action": ACTION_CANCEL}, ID)]

    listing = {"invocations": [{"invocation_id": ID, "state": STATE_COMPLETED}]}
    fake = FakeInvoker(listing)
    code, lines = _main(["list"], fake)
    assert code == 0
    (payload, session_id), *_ = fake.calls
    assert payload == {"action": ACTION_LIST}
    assert (
        lines[0] == session_id and len(session_id) >= SESSION_ID_MIN
    ), "a fresh session, printed first"
    assert json.loads("\n".join(lines[1:])) == {"invocation_id": session_id, **listing}

    config = tmp_path / "developer-config"
    (config / "steering").mkdir(parents=True)
    (config / "settings.json").write_text('{"fan_out_developers": true}\n', encoding="utf-8")
    (config / "steering" / "developer.md").write_text("# Steering · dev\n", encoding="utf-8")
    fake = FakeInvoker({"digest": "sha256:abc"})
    code, lines = _main(["publish-config", "--type", "developer", "--dir", str(config)], fake)
    assert code == 0
    (payload, session_id), *_ = fake.calls
    assert lines[0] == session_id
    assert payload == {
        "action": ACTION_PUBLISH_CONFIG,
        "type": "developer",
        "files": {
            "settings.json": '{"fan_out_developers": true}\n',
            "steering/developer.md": "# Steering · dev\n",
        },
    }
    assert json.loads("\n".join(lines[1:]))["digest"] == "sha256:abc"


# --- the expected Maven snapshot digest ---------------------------------------------------------


def test_abx_payload_carries_the_expected_m2_digest_when_a_baseline_is_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = tmp_path / "aa-arm-cache-baseline"
    for name in ("org/example/a/1.0/a-1.0.jar", "org/example/a/1.0/a-1.0.pom"):
        target = baseline / "m2" / "repository" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(name, encoding="utf-8")
    record = describe_baseline(baseline)
    assert record is not None
    expected = record.digest
    assert client.expected_m2_digest({}) is None
    assert client.expected_m2_digest({ARM_CACHE_BASELINE_ENV: ""}) is None, "empty is unset"
    assert client.expected_m2_digest({ARM_CACHE_BASELINE_ENV: str(baseline)}) == expected

    # Set: the abx payload carries the local snapshot's digest for the preflight to compare.
    fake = FakeInvoker({"run_id": "run-4", "status": "accepted"})
    code, lines = _main(
        ["abx", "--arm", "X", "--tasks", "t1", "--corpus", CORPUS, "--invocation-id", ID],
        fake,
        env={ARM_CACHE_BASELINE_ENV: str(baseline)},
    )
    assert code == 0 and lines[0] == ID
    assert fake.calls == [
        (
            {
                "action": ACTION_ABX,
                "arm": "X",
                "tasks": ["t1"],
                "corpus": CORPUS,
                "overrides": {"harness": {"corpus": CORPUS}},
                "expected_m2_digest": expected,
            },
            ID,
        )
    ]

    # Unset: no key at all (the orchestrator's preflight then checks the snapshot's own digest only).
    fake = FakeInvoker({"run_id": "run-5", "status": "accepted"})
    code, lines = _main(
        ["abx", "--arm", "X", "--tasks", "t1", "--corpus", CORPUS, "--invocation-id", ID],
        fake,
        env={},
    )
    assert code == 0
    assert "expected_m2_digest" not in fake.calls[0][0]

    # Only abx carries it: a run flow has no Maven snapshot to compare.
    fake = FakeInvoker({"run_id": "run-6", "status": "accepted"})
    code, _ = _main(
        ["run", "--requirements", "x", "--invocation-id", ID],
        fake,
        env={ARM_CACHE_BASELINE_ENV: str(baseline)},
    )
    assert code == 0 and "expected_m2_digest" not in fake.calls[0][0]

    # A variable naming something that is not a directory is a configuration error: exit 2, the id
    # printed first, nothing sent.
    fake = FakeInvoker()
    code, lines = _main(
        ["abx", "--arm", "X", "--tasks", "t1", "--corpus", CORPUS, "--invocation-id", ID],
        fake,
        env={ARM_CACHE_BASELINE_ENV: str(tmp_path / "absent")},
    )
    assert code == 2 and lines == [ID] and fake.calls == []
    assert ARM_CACHE_BASELINE_ENV in capsys.readouterr().err


# --- configuration errors -----------------------------------------------------------------------


def test_configuration_errors_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # No ARN anywhere: no flag, no deployment.json at --state, no environment variable. Exit 2 before
    # any client is built (boto3 would be the next step, and it is never reached).
    monkeypatch.setattr(client, "boto3_invoker", lambda *a, **k: pytest.fail("boto3 reached"))
    lines: list[str] = []
    code = client.main(
        ["status", "--invocation-id", ID, "--state", str(tmp_path / "absent.json")],
        out=lines.append,
        env={},
    )
    assert code == 2
    assert lines == [ID], "the id is still the first (and only) stdout line"
    err = capsys.readouterr().err
    assert (
        "--runtime-arn" in err and "absent.json" in err and runtime_arn_env("orchestrator") in err
    )

    # An overrides file with an unknown key is refused before anything is sent.
    monkeypatch.setattr(
        client,
        "validate_overrides",
        lambda doc: (_ for _ in ()).throw(ValueError("unknown overrides key 'bogus'")),
    )
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"bogus": 1}), encoding="utf-8")
    fake = FakeInvoker()
    code, lines = _main(
        ["run", "--requirements", "x", "--overrides", str(overrides), "--invocation-id", ID], fake
    )
    assert code == 2 and lines == [ID]
    assert fake.calls == [], "nothing is sent on a configuration error"
    assert "bogus" in capsys.readouterr().err

    # Unreadable overrides JSON, a short --invocation-id, empty requirements, a missing config dir.
    overrides.write_text("{not json", encoding="utf-8")
    code, _ = _main(["run", "--requirements", "x", "--overrides", str(overrides)], fake)
    assert code == 2
    code, _ = _main(["status", "--invocation-id", "aa-short"], fake)
    assert code == 2
    code, _ = _main(["run", "--requirements", "   "], fake)
    assert code == 2
    code, _ = _main(
        ["publish-config", "--type", "developer", "--dir", str(tmp_path / "nope")], fake
    )
    assert code == 2
    assert fake.calls == []


def test_runtime_arn_resolution_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[tuple[str, str | None]] = []

    def fake_factory(
        runtime_arn: str, region: str | None, qualifier: str = "live", profile: str | None = None
    ) -> FakeInvoker:
        built.append((runtime_arn, region))
        return FakeInvoker({"state": STATE_COMPLETED})

    monkeypatch.setattr(client, "boto3_invoker", fake_factory)
    state = tmp_path / "deployment.json"
    state_arn = ARN.replace("abc123", "fromstate")
    state.write_text(
        json.dumps({"runtimes": {"orchestrator": {"arn": state_arn}}}), encoding="utf-8"
    )
    env_arn = ARN.replace("abc123", "fromenv")
    env = {runtime_arn_env("orchestrator"): env_arn}
    assert runtime_arn_env("orchestrator") == RUNTIME_ARN_ENV_PREFIX + "ORCHESTRATOR"

    # The flag wins; the region comes from the ARN when neither --region nor the environment says.
    code = client.main(
        ["status", "--invocation-id", ID, "--runtime-arn", ARN, "--state", str(state)],
        out=lambda _s: None,
        env=env,
    )
    assert code == 0 and built[-1] == (ARN, "eu-west-1")
    # Then deployment.json's orchestrator entry.
    code = client.main(
        ["status", "--invocation-id", ID, "--state", str(state), "--region", "us-east-1"],
        out=lambda _s: None,
        env=env,
    )
    assert code == 0 and built[-1] == (state_arn, "us-east-1")
    # Then the environment variable.
    code = client.main(
        ["status", "--invocation-id", ID, "--state", str(tmp_path / "absent.json")],
        out=lambda _s: None,
        env=env,
    )
    assert code == 0 and built[-1] == (env_arn, "eu-west-1")


# --- the boto3 transport ------------------------------------------------------------------------


def test_boto3_invoker_call_shape_over_a_fake_module(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    constructed: list[tuple[str, dict[str, Any]]] = []
    answer = {"invocation_id": ID, "run_id": "run-9", "status": "accepted"}

    class FakeClient:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "statusCode": 200,
                "contentType": "application/json",
                "response": io.BytesIO(json.dumps(answer).encode("utf-8")),
            }

    fake_boto3 = types.ModuleType("boto3")
    sessions: list[dict[str, Any]] = []

    class FakeSession:
        def __init__(self, **kwargs: Any) -> None:
            sessions.append(kwargs)

        def client(self, service: str, **kwargs: Any) -> FakeClient:
            constructed.append((service, kwargs))
            return FakeClient()

    fake_boto3.Session = FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    # One Session under the resolved profile, the client from it.
    invoke = client.boto3_invoker(ARN, "eu-west-1", profile="lorekeeper")
    assert sessions == [{"profile_name": "lorekeeper", "region_name": "eu-west-1"}]
    [(service, options)] = constructed
    assert service == "bedrock-agentcore" and list(options) == ["config"]
    assert options["config"].read_timeout == client.INVOKE_READ_TIMEOUT_S
    got = invoke({"action": ACTION_RUN, "requirements": "x", "overrides": {}}, session_id=ID)
    assert got == answer
    [call] = calls
    assert call["agentRuntimeArn"] == ARN
    assert call["runtimeSessionId"] == ID
    assert call["qualifier"] == "live"
    assert call["contentType"] == "application/json" and call["accept"] == "application/json"
    assert json.loads(call["payload"].decode("utf-8")) == {
        "action": ACTION_RUN,
        "requirements": "x",
        "overrides": {},
    }


# --- --help -------------------------------------------------------------------------------------


def test_help_lists_the_seven_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    assert set(client.SUBCOMMAND_FOR_ACTION) == set(ACTIONS), "one subcommand per action"
    assert set(client.SUBCOMMAND_FOR_ACTION.values()) == set(SUBCOMMANDS)
    with pytest.raises(SystemExit) as exc:
        client.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in SUBCOMMANDS:
        assert name in out, name
    # And as the module is actually invoked, `python -m extensions.agentcore.client --help`.
    completed = processes.run(
        [sys.executable, "-m", "extensions.agentcore.client", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    for name in SUBCOMMANDS:
        assert name in completed.stdout, name


def test_the_orchestrator_call_waits_for_a_synchronous_answer() -> None:
    """The wait covers the longest synchronous invocation: a request still being answered is not
    sent a second time."""
    from extensions.agentcore.constants import tunable

    assert client.INVOKE_READ_TIMEOUT_S == tunable("sync_cap_s") + 60
    assert client.INVOKE_READ_TIMEOUT_S > 600
