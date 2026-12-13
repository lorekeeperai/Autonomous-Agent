"""The deploy's Bedrock policy covers the code's role-model defaults.

`model_arns` grants every role default beside the operator's `model_ids`: a role whose default is
not granted fails with `AccessDeniedException` on `bedrock:InvokeModelWithResponseStream`.
These tests read
`ROLE_MODEL_DEFAULTS`, so they keep holding when a default changes.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import ROLE_MODEL_DEFAULTS
from extensions.agentcore.builders_runtime import (
    INFERENCE_PROFILE_PREFIXES,
    model_arns,
    runtime_policy,
)
from extensions.agentcore.deploy_config import DeployConfig
from extensions.agentcore.deploy_state import DeploymentState
from tests.unit.test_agentcore_builders_runtime import (
    ACCOUNT,
    REGION,
    _access_point_arns,
    _config,
)
from tests.unit.test_agentcore_deploy_commands import FakeAccount, Harness

#: The operator's `model_ids` entry: the tests need an id distinct from the role defaults.
OPERATOR_ID = "us.anthropic.claude-opus-5-5"


def _expected_arns(model_id: str) -> set[str]:
    head, dot, rest = model_id.partition(".")
    if dot and head in INFERENCE_PROFILE_PREFIXES:
        return {
            f"arn:aws:bedrock:*::foundation-model/{rest}",
            f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/{model_id}",
        }
    return {f"arn:aws:bedrock:*::foundation-model/{model_id}"}


def _invoke_resources(config: DeployConfig) -> list[str]:
    policy = runtime_policy(
        "business",
        config,
        access_point_arns=_access_point_arns(),
        memory_arn=f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:memory/m-1",
        log_group_arn=f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/bedrock-agentcore/runtimes/*",
    )
    (invoke,) = [s for s in policy["Statement"] if s.get("Sid") == "BedrockInvoke"]
    resources = invoke["Resource"]
    return [resources] if isinstance(resources, str) else list(resources)


def test_every_role_default_is_in_the_bedrock_policy() -> None:
    config = _config(model_ids=[OPERATOR_ID])
    arns = set(model_arns(config))
    resources = set(_invoke_resources(config))
    for role, model_id in ROLE_MODEL_DEFAULTS.items():
        assert _expected_arns(model_id) <= arns, role
        assert _expected_arns(model_id) <= resources, role


def test_model_ids_are_still_granted() -> None:
    config = _config(model_ids=[OPERATOR_ID, "anthropic.claude-plain-1"])
    arns = model_arns(config)
    assert _expected_arns(OPERATOR_ID) <= set(arns)
    assert "arn:aws:bedrock:*::foundation-model/anthropic.claude-plain-1" in arns
    assert len(arns) == len(set(arns)), "deduplicated"
    # The operator's ids lead, in their order; a role default they also list is granted once.
    assert set(arns[:3]) == _expected_arns(OPERATOR_ID) | {
        "arn:aws:bedrock:*::foundation-model/anthropic.claude-plain-1"
    }
    default = next(iter(ROLE_MODEL_DEFAULTS.values()))
    both = model_arns(_config(model_ids=[default, OPERATOR_ID]))
    assert len(both) == len(set(both))
    assert set(both[: len(_expected_arns(default))]) == _expected_arns(default)


def _plan_lines(tmp_path: Path, model_ids: list[str]) -> list[str]:
    harness = Harness(FakeAccount(), tmp_path)
    harness.config = _config(model_ids=model_ids)
    harness.deployer(DeploymentState.empty()).plan()
    return harness.lines


def _role_default_line(role: str, model_id: str) -> str:
    return (
        f"plan: role default {model_id} ({role}) is not in model_ids - the policy grants it from "
        "the code's defaults"
    )


def test_plan_names_a_role_default_outside_model_ids(tmp_path: Path) -> None:
    lines = _plan_lines(tmp_path / "outside", [OPERATOR_ID])
    for role, model_id in ROLE_MODEL_DEFAULTS.items():
        assert _role_default_line(role, model_id) in lines, role
    # Printed before the VPC endpoint lines.
    endpoint = next(i for i, line in enumerate(lines) if "VPC endpoint" in line)
    for role, model_id in ROLE_MODEL_DEFAULTS.items():
        assert lines.index(_role_default_line(role, model_id)) < endpoint

    # A default the config lists is not named.
    # Roles may share one id: list each id once.
    listed = list(dict.fromkeys(ROLE_MODEL_DEFAULTS.values()))
    lines = _plan_lines(tmp_path / "listed", [OPERATOR_ID, *listed])
    assert not any("role default" in line for line in lines)


def test_exit_criteria_deploy_policy_covers_role_defaults(tmp_path: Path) -> None:
    """Every role default is granted beside `model_ids`, and the plan says
    which ones came from the code's defaults."""
    config = _config(model_ids=[OPERATOR_ID])
    arns = model_arns(config)
    wanted = set().union(
        _expected_arns(OPERATOR_ID), *(_expected_arns(m) for m in ROLE_MODEL_DEFAULTS.values())
    )
    assert set(arns) == wanted
    assert len(arns) == len(set(arns))
    assert "*" not in arns
    lines = _plan_lines(tmp_path, [OPERATOR_ID])
    named = [line for line in lines if line.startswith("plan: role default ")]
    assert named == [
        _role_default_line(role, m) for role, m in ROLE_MODEL_DEFAULTS.items() if m != OPERATOR_ID
    ]
