"""The AgentCore preflight's eighth check,
`models` - each role runtime's execution role may invoke the role's resolved model, read by
`iam:SimulatePrincipalPolicy` on that role (not by a Converse call, which would run under the
harness's own credentials and pass whatever the role may do)."""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.config import ROLE_MODEL_DEFAULTS
from extensions.agentcore import preflight as preflight_module
from extensions.agentcore.builders_runtime import runtime_policy
from extensions.agentcore.constants import MAX_LIFETIME_S, runtime_arn_env
from extensions.agentcore.preflight import agentcore_preflight, check_models
from tests.unit.test_agentcore_benchmark_backend import (
    ARN,
    _env,
    _FakeControl,
    _roots,
    _store_probe_ok,
)
from tests.unit.test_agentcore_builders_runtime import (
    LOG_GROUP_ARN,
    MEMORY_ARN,
    _access_point_arns,
    _config,
    _runtime_arns,
)

ACCOUNT = "123456789012"
REGION = "us-east-1"
ACTION = "bedrock:InvokeModelWithResponseStream"


def _role_arn(runtime: str) -> str:
    return f"arn:aws:iam::{ACCOUNT}:role/aa-agentcore-{runtime}"


class _RoleControl(_FakeControl):
    """`_FakeControl` whose `get_agent_runtime` also names the runtime's execution role."""

    def get_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        described = super().get_agent_runtime(**kwargs)
        runtime = kwargs["agentRuntimeId"].removeprefix("aa_").split("-", 1)[0]
        return {**described, "roleArn": _role_arn(runtime)}


class _FakeIam:
    """`simulate_principal_policy` answering `decisions[role arn]` (default `allowed`) per resource."""

    def __init__(
        self, decisions: Mapping[str, str] | None = None, *, fault: Exception | None = None
    ) -> None:
        self.decisions = dict(decisions or {})
        self.fault = fault
        self.calls: list[dict[str, Any]] = []

    def simulate_principal_policy(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.fault is not None:
            raise self.fault
        decision = self.decisions.get(kwargs["PolicySourceArn"], "allowed")
        return {
            "EvaluationResults": [
                {
                    "EvalActionName": action,
                    "EvalDecision": decision,
                    "ResourceSpecificResults": [
                        {"EvalResourceName": arn, "EvalResourceDecision": decision}
                        for arn in kwargs["ResourceArns"]
                    ],
                }
                for action in kwargs["ActionNames"]
            ],
            "IsTruncated": False,
        }


def _common(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    root, config, admin = _roots(tmp_path)
    common: dict[str, Any] = {
        "env": _env(),
        "budget_s": 60,
        "max_lifetime_s": MAX_LIFETIME_S,
        "control": _RoleControl(),
        "root": root,
        "config_root": config,
        "admin_root": admin,
        "store_probe": _store_probe_ok,
    }
    common.update(overrides)
    return common


def test_allowed_roles_pass() -> None:
    env = _env(AA_MODEL_DEVELOPER="us.anthropic.claude-fable-5-1")
    iam = _FakeIam()
    check = check_models(_RoleControl(), env, iam=iam)
    assert check["ok"] is True and check["ran"] is True
    # Each role is simulated twice - its chat model under the streaming
    # action, then the store's embedding model under `bedrock:InvokeModel`.
    chat = [call for call in iam.calls if call["ActionNames"] == [ACTION]]
    store = [call for call in iam.calls if call["ActionNames"] == ["bedrock:InvokeModel"]]
    assert len(chat) + len(store) == len(iam.calls)
    for calls in (chat, store):
        assert [call["PolicySourceArn"] for call in calls] == [
            _role_arn("business"),
            _role_arn("architect"),
            _role_arn("developer"),
        ]
    business = ROLE_MODEL_DEFAULTS["business"]
    base = business.split(".", 1)[1]
    assert chat[0]["ResourceArns"] == [
        f"arn:aws:bedrock:{REGION}::foundation-model/{base}",
        f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/{business}",
    ]
    # The invocation's AA_MODEL_<ROLE> wins over the default.
    assert chat[2]["ResourceArns"][-1].endswith("inference-profile/us.anthropic.claude-fable-5-1")
    roles = check["roles"]
    assert set(roles) == {"business", "architect_design", "developer"}
    assert roles["developer"]["model"] == "us.anthropic.claude-fable-5-1"
    assert roles["architect_design"]["model"] == ROLE_MODEL_DEFAULTS["architect_design"]
    assert roles["business"]["role_arn"] == _role_arn("business")
    assert all(entry["decision"] == "allowed" for entry in roles.values())
    assert "3 roles allowed" in check["detail"]


def test_an_implicit_deny_refuses_naming_role_and_model(tmp_path: Path) -> None:
    iam = _FakeIam({_role_arn("business"): "implicitDeny"})
    check = check_models(_RoleControl(), _env(), iam=iam)
    assert check["ok"] is False
    business = ROLE_MODEL_DEFAULTS["business"]
    # A role denied everything is named for its chat model and for the store model.
    chat_refusal = f"business: {business} implicitDeny under {_role_arn('business')}"
    assert check["detail"].startswith(f"{chat_refusal}; business: bedrock:InvokeModel on the store")

    # Through the whole preflight: the verdict refuses on `models`, by name, before any spend.
    verdict = agentcore_preflight(**_common(tmp_path), iam=iam)
    assert not verdict.ok
    assert [name for name, c in verdict.checks.items() if not c["ok"]] == ["models"]
    assert f"models: business: {business} implicitDeny" in verdict.refusal

    # Two failing roles: one entry each.
    two = check_models(
        _RoleControl(),
        _env(),
        iam=_FakeIam(
            {_role_arn("business"): "implicitDeny", _role_arn("developer"): "explicitDeny"}
        ),
    )
    assert two["ok"] is False and two["detail"].count(" under ") == 4
    assert "developer: " in two["detail"] and "explicitDeny" in two["detail"]


def test_a_simulation_fault_is_not_run_not_a_refusal(tmp_path: Path) -> None:
    fault = PermissionError("AccessDenied: not authorized to perform iam:SimulatePrincipalPolicy")
    check = check_models(_RoleControl(), _env(), iam=_FakeIam(fault=fault))
    assert check["ok"] is True and check["ran"] is False
    assert check["detail"].startswith("not run")
    assert "AccessDenied" in check["detail"]
    verdict = agentcore_preflight(**_common(tmp_path), iam=_FakeIam(fault=fault))
    assert verdict.ok and "models: not run" in verdict.line()

    # No client can be built: not run, with the reason; the factory is called lazily, once.
    built: list[Any] = []

    def broken(env: Mapping[str, str]) -> Any:
        built.append(env)
        raise RuntimeError("no credentials")

    no_client = check_models(_RoleControl(), _env(), iam_factory=broken)
    assert no_client["ok"] is True and no_client["ran"] is False
    assert "no credentials" in no_client["detail"] and len(built) == 1

    # A role whose runtime ARN is absent from the environment: not run for that role, by name.
    env = _env()
    del env[runtime_arn_env("architect")]
    partial = check_models(_RoleControl(), env, iam=_FakeIam())
    assert partial["ok"] is True and partial["ran"] is True
    assert (
        "architect_design" in partial["detail"]
        and runtime_arn_env("architect") in partial["detail"]
    )
    assert partial["roles"]["architect_design"]["decision"] is None

    # A runtime that names no execution role: not run, and no IAM client built.
    unbuilt: list[Any] = []
    bare = check_models(_FakeControl(), _env(), iam_factory=lambda e: unbuilt.append(e))
    assert bare["ok"] is True and bare["ran"] is False and unbuilt == []
    assert "roleArn" in bare["detail"]


def test_the_orchestrator_policy_may_simulate_the_role_policies() -> None:
    config = _config()

    def policy(runtime: str) -> dict[str, Any]:
        return runtime_policy(
            runtime,
            config,
            access_point_arns=_access_point_arns(),
            memory_arn=MEMORY_ARN,
            runtime_arns=_runtime_arns() if runtime == "orchestrator" else None,
            log_group_arn=LOG_GROUP_ARN,
        )

    statements = policy("orchestrator")["Statement"]
    (simulate,) = [
        s for s in statements if "iam:SimulatePrincipalPolicy" in json.dumps(s.get("Action"))
    ]
    actions = simulate["Action"] if isinstance(simulate["Action"], list) else [simulate["Action"]]
    assert actions == ["iam:SimulatePrincipalPolicy"] and simulate["Effect"] == "Allow"
    resources = simulate["Resource"]
    assert sorted(resources) == sorted(
        _role_arn(runtime) for runtime in ("business", "architect", "developer")
    )
    for runtime in ("business", "architect", "developer", "arm"):
        assert "iam:" not in json.dumps(policy(runtime)), runtime


def test_exit_criteria_agentcore_preflight_models(tmp_path: Path) -> None:
    """The `models` check, end to end."""
    assert preflight_module.CHECKS == (
        "endpoints",
        "efs",
        "config_mount",
        "memory",
        "store",
        "maven_snapshot",
        "budget",
        "models",
    )
    doc = preflight_module.__doc__ or ""
    assert "Eight checks" in doc
    # boto3 only inside the default factories, never at import time.
    tree = ast.parse(Path(preflight_module.__file__).read_text(encoding="utf-8"))
    top_level = [
        alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ] + [node.module or "" for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert "boto3" not in top_level
    assert callable(preflight_module.default_iam_client)

    # A green preflight over allowed roles records the eight checks and the per-role facts.
    green = agentcore_preflight(**_common(tmp_path), iam=_FakeIam())
    assert green.ok and set(green.checks) == set(preflight_module.CHECKS)
    record = green.record()["checks"]["models"]
    assert record["ok"] is True and set(record["roles"]) == {
        "business",
        "architect_design",
        "developer",
    }
    assert "models: 3 roles allowed" in green.line()
    # The runtime ids read are the ones the environment names.
    assert ARN.format(name="business").rsplit("/", 1)[-1] in json.dumps(record)
