"""The AgentCore arm CLI preflight: where the version comes from, and `not judged` as a refusal
behind a switch.

(a) No existing preflight answer of the arm runtime can carry the version: of the AgentCore
preflight's checks, `endpoints` reads the control plane and `store` spawns the Lorekeeper server
inside the orchestrator's own session (`runtime=""`, `image=""`) - no check invokes the arm
runtime, and the store probe holds no arm session to share. `ArmLauncher.cli_version` therefore
uses one throwaway session; the first two tests pin both facts.

(b) `arm_provider.ARM_CLI_NOT_JUDGED_REFUSES` (default False): when True an answer naming no
version is refused in three lines, exit 2, instead of `arm cli: not judged`.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import arm_provider
from autonomous_agent.harness.arm_run import arm_cli_check
from extensions.agentcore import preflight
from extensions.agentcore.arm_launch import ArmLauncher

NEW = "99.0.0 (Claude Code)"
OLD = "2.1.1 (Claude Code)"
ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_arm-abcdefghij"


# --- (a) no preflight check reaches the arm runtime ---------------------------------------------------


class _Control:
    """The control plane as the preflight reads it; it has no data-plane `invoke`."""

    def get_agent_runtime_endpoint(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"status": "READY", "agentRuntimeVersion": "1"}

    def get_agent_runtime(self, **kwargs: Any) -> Mapping[str, Any]:
        return {}

    def get_memory(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"memory": {"status": "ACTIVE"}}


def test_no_check_of_the_agentcore_preflight_invokes_the_arm_runtime(tmp_path: Path) -> None:
    probes: list[dict[str, Any]] = []

    class _Verdict:
        ok, reason, attempts, tools = True, "", 1, ()

    def store_probe(runner: Any, **kwargs: Any) -> Any:
        probes.append(kwargs)
        return _Verdict()

    env = {
        "AA_AGENTCORE_RUNTIME_ARN_ARM": ARN,
        "LOREKEEPER_S3_KB_BUCKET": "synthetic-bucket",
        "LOREKEEPER_AWS_REGION": "us-east-1",
    }
    preflight.agentcore_preflight(
        env=env,
        budget_s=60,
        max_lifetime_s=28800,
        control=_Control(),  # type: ignore[arg-type]
        root=tmp_path,
        config_root=tmp_path / "config",
        admin_root=tmp_path / "admin",
        store_probe=store_probe,  # type: ignore[arg-type]
        store_runner=lambda *a, **k: None,
        toolchain="node",
    )
    # The store probe is a process of the orchestrator's own session: no runtime, no image, no
    # session id - nothing an arm session could be shared with.
    for probe in probes:
        assert probe["runtime"] == "" and probe["image"] == ""
        assert "session_id" not in probe
    # And the module never calls the data plane: the control-plane stub above has no `invoke`.
    source = inspect.getsource(preflight)
    assert ".invoke(" not in source and "invoke_agent_runtime" not in source


class _Client:
    def __init__(self, answer: Mapping[str, Any]) -> None:
        self.answer = answer
        self.invokes: list[str] = []
        self.stops: list[str] = []

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        self.invokes.append(session_id)
        return self.answer

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        self.stops.append(session_id)


def test_the_version_costs_one_session_that_is_stopped() -> None:
    client = _Client({"cli_version": NEW})
    assert ArmLauncher(client, ARN).cli_version("benchmark-t-01012027T0000") == NEW
    assert len(client.invokes) == 1 and client.stops == client.invokes


# --- (b) the switch ---------------------------------------------------------------------------------------


def test_the_switch_is_off_today_and_says_when_and_why() -> None:
    assert arm_provider.ARM_CLI_NOT_JUDGED_REFUSES is False
    source = inspect.getsource(arm_provider)
    comment = source.split("ARM_CLI_NOT_JUDGED_REFUSES = ")[0].rsplit("\n\n", 1)[-1]
    assert "preflight" in comment


def test_with_the_switch_off_no_version_is_not_judged_and_the_run_goes_on() -> None:
    for text in ("", None, "sh: claude: not found"):
        line, refusal = arm_cli_check(["a", "x"], text, where="the arm runtime")
        assert refusal is None
        assert line == (
            "arm cli: not judged - the arm runtime reported no version; recorded, not refused"
        )
    assert arm_provider.cli_refusal("", where="w", not_judged_refuses=False) is None


def test_with_the_switch_on_no_version_is_refused_in_three_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(arm_provider, "ARM_CLI_NOT_JUDGED_REFUSES", True)
    line, refusal = arm_cli_check(["b"], "", where="the arm runtime")
    assert line == "arm cli: REFUSED - the arm runtime reported no version"
    assert refusal is not None
    lines = refusal.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("arm cli: REFUSED - the arm runtime reported no Claude Code version")
    assert arm_provider.MIN_CLI_FOR_DEFAULT_MODEL in lines[1]
    assert "redeploy" in lines[2] and "ARM_CLI_NOT_JUDGED_REFUSES" in lines[2]
    # A version that is named is judged, and arm X alone asks nothing.
    line, refusal = arm_cli_check(["b"], NEW, where="w")
    assert "ok" in line and refusal is None
    line, refusal = arm_cli_check(["b"], OLD, where="w")
    assert "REFUSED" in line and refusal is not None and "older than" in refusal
    assert arm_cli_check(["x"], "", where="w") == ("", None)
    # The explicit argument wins over the constant.
    assert arm_provider.cli_refusal("", where="w", not_judged_refuses=False) is None
    assert "not judged" in arm_provider.cli_line("", where="w", not_judged_refuses=False)


def test_a_refused_unjudged_runtime_ends_the_launch_at_the_preflight_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch prints the refusal and returns the preflight exit (2) on both backends: the
    source hands `arm_cli_check`'s refusal to `EXIT_PREFLIGHT` wherever it calls it."""
    from autonomous_agent.harness import arm_run as abx_benchmark

    assert abx_benchmark.EXIT_PREFLIGHT == 2
    source = inspect.getsource(abx_benchmark._run_task)
    calls = source.split("arm_cli_check(")[1:]
    assert len(calls) == 2
    for call in calls:
        assert "if cli_refused:" in call[:400] and "return EXIT_PREFLIGHT" in call[:500]
