"""The deploy grants the store's embedding model to every runtime role.

Without the grant the store server's query embedding fails with `AccessDeniedException … is not
authorized to perform: bedrock:InvokeModel on resource: …:inference-profile/global.cohere.embed-v4:0`
and the store searches by substring. Every runtime's session can start the store server (the
orchestrator's requirements gate, the agent arm, the three role sessions), so every execution
role gets `bedrock:InvokeModel` on the store model - its inference profile and the foundation
model the profile routes to - and nothing wider.
"""

from __future__ import annotations

import io
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.grounding import server_stderr
from extensions.agentcore import builders_runtime, deploy_config, preflight
from extensions.agentcore.constants import RUNTIMES
from extensions.agentcore.deploy_config import DeployConfig
from extensions.agentcore.deploy_state import DeploymentState
from extensions.agentcore.preflight import check_models
from tests.unit.test_agentcore_benchmark_backend import _env
from tests.unit.test_agentcore_builders_runtime import (
    ACCOUNT,
    REGION,
    _config,
    _policy_for,
)
from tests.unit.test_agentcore_deploy_commands import _applied
from tests.unit.test_agentcore_preflight_models import _FakeIam, _role_arn, _RoleControl

STORE_MODEL = "global.cohere.embed-v4:0"
PROFILE_ARN = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/{STORE_MODEL}"
FOUNDATION_ARN = "arn:aws:bedrock:*::foundation-model/cohere.embed-v4:0"
#: A `global.` profile is also authorised on the region-less foundation model (the Bedrock user
#: guide, *Global cross-Region inference - IAM policy requirements*); named beside the wildcard
#: form so the grant does not rest on `*` matching an empty region.
GLOBAL_FOUNDATION_ARN = "arn:aws:bedrock:::foundation-model/cohere.embed-v4:0"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _store_statement(policy: Mapping[str, Any]) -> dict[str, Any]:
    (statement,) = [s for s in policy["Statement"] if s.get("Sid") == "StoreEmbedding"]
    return dict(statement)


def _listed(value: Any) -> list[str]:
    return [value] if isinstance(value, str) else list(value)


def test_every_store_running_role_is_granted_invoke_on_the_store_model() -> None:
    assert _config().store_model_ids == (STORE_MODEL,)
    for runtime in RUNTIMES:
        statement = _store_statement(_policy_for(runtime))
        assert statement["Effect"] == "Allow"
        assert _listed(statement["Action"]) == ["bedrock:InvokeModel"]
        assert PROFILE_ARN in _listed(statement["Resource"])
        assert FOUNDATION_ARN in _listed(statement["Resource"])
        assert GLOBAL_FOUNDATION_ARN in _listed(statement["Resource"])


def test_the_statement_names_the_profile_and_its_foundation_model_and_nothing_wider() -> None:
    config = _config()
    assert builders_runtime.store_model_arns(config) == [
        FOUNDATION_ARN,
        GLOBAL_FOUNDATION_ARN,
        PROFILE_ARN,
    ]
    for runtime in RUNTIMES:
        policy = _policy_for(runtime, config)
        statement = _store_statement(policy)
        assert sorted(_listed(statement["Resource"])) == sorted(
            [FOUNDATION_ARN, GLOBAL_FOUNDATION_ARN, PROFILE_ARN]
        )
        assert "Condition" not in statement
        # The chat statement holds the chat models only: the store model does not ride the streaming grant.
        (chat,) = [s for s in policy["Statement"] if s.get("Sid") == "BedrockInvoke"]
        assert not any("cohere" in arn for arn in _listed(chat["Resource"]))
    # A bare (unprefixed) id is the foundation model alone; no id, no statement.
    bare = _config(store_model_ids=["amazon.titan-embed-text-v2:0"])
    assert builders_runtime.store_model_arns(bare) == [
        "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-text-v2:0"
    ]
    none = _config(store_model_ids=[])
    assert not [
        s for s in _policy_for("business", none)["Statement"] if s["Sid"] == "StoreEmbedding"
    ]


def _lorekeeper_source() -> Path | None:
    """The Lorekeeper package the build uses: beside the interpreter the operator's file names."""
    operator = REPO_ROOT / project_config.CONFIG_FILENAME
    try:
        python = tomllib.loads(operator.read_text(encoding="utf-8")).get("lorekeeper_python", "")
    except OSError, tomllib.TOMLDecodeError:
        return None
    for parent in Path(str(python)).parents:
        candidate = parent / "lorekeeper" / "models" / "config.py"
        if candidate.is_file():
            return parent / "lorekeeper"
    return None


def test_the_default_id_is_the_store_servers_default() -> None:
    (default,) = project_config.load_defaults()["agentcore"]["deploy"]["store_model_ids"]
    assert default == STORE_MODEL
    source = _lorekeeper_source()
    if source is None:
        pytest.skip("the Lorekeeper source the build uses is not on this machine")
    assert f'default="{default}"' in (source / "models" / "config.py").read_text(encoding="utf-8")
    embeddings = (source / "storage" / "embeddings.py").read_text(encoding="utf-8")
    assert f'model_id: str = "{default}"' in embeddings


def _operator_file(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "autonomous_agent.toml"
    path.write_text(
        "[agentcore.deploy]\n"
        f'region = "{REGION}"\naccount = "{ACCOUNT}"\nvpc_id = "vpc-0123456789abcdef0"\n'
        'subnets = ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"]\n'
        f'image_tag = "2026-11-abc1234"\n{extra}'
        '[agentcore.deploy.store]\nLOREKEEPER_S3_KB_BUCKET = "kb-bucket"\n',
        encoding="utf-8",
    )
    return path


def test_the_operator_file_overrides_the_store_model(tmp_path: Path) -> None:
    assert "store_model_ids" in deploy_config.TOP_LEVEL_KEYS
    default = DeployConfig.load(_operator_file(tmp_path), env={})
    assert default.store_model_ids == (STORE_MODEL,)
    other = "us.amazon.titan-embed-text-v2:0"
    overridden = DeployConfig.load(
        _operator_file(tmp_path, f'store_model_ids = ["{other}"]\n'), env={}
    )
    assert overridden.store_model_ids == (other,)
    statement = _store_statement(_policy_for("arm", overridden))
    assert sorted(_listed(statement["Resource"])) == sorted(
        [
            "arn:aws:bedrock:*::foundation-model/amazon.titan-embed-text-v2:0",
            f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/{other}",
        ]
    )
    with pytest.raises(ValueError, match="store_model_ids"):
        _config(store_model_ids=["not a model id"])


class _StoreDenyingIam(_FakeIam):
    """Allows the chat action everywhere and denies the store action under `denied` role ARNs."""

    def __init__(self, denied: set[str]) -> None:
        super().__init__()
        self.denied = denied

    def simulate_principal_policy(self, **kwargs: Any) -> dict[str, Any]:
        answer = super().simulate_principal_policy(**kwargs)
        if (
            kwargs["ActionNames"] == [preflight.STORE_MODEL_ACTION]
            and kwargs["PolicySourceArn"] in self.denied
        ):
            for result in answer["EvaluationResults"]:
                result["EvalDecision"] = "implicitDeny"
                for specific in result["ResourceSpecificResults"]:
                    specific["EvalResourceDecision"] = "implicitDeny"
        return answer


def test_preflight_refuses_a_role_without_the_grant_naming_it() -> None:
    assert preflight.STORE_MODEL_ACTION == "bedrock:InvokeModel"
    allowed = _FakeIam()
    check = check_models(_RoleControl(), _env(), iam=allowed)
    assert check["ok"] is True
    store_calls = [c for c in allowed.calls if c["ActionNames"] == [preflight.STORE_MODEL_ACTION]]
    assert [c["PolicySourceArn"] for c in store_calls] == [
        _role_arn("business"),
        _role_arn("architect"),
        _role_arn("developer"),
    ]
    assert all(
        f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/{STORE_MODEL}" in c["ResourceArns"]
        for c in store_calls
    )
    assert check["roles"]["architect_design"]["store_model"] == STORE_MODEL
    assert check["roles"]["architect_design"]["store_decision"] == "allowed"

    refused = check_models(_RoleControl(), _env(), iam=_StoreDenyingIam({_role_arn("architect")}))
    assert refused["ok"] is False
    detail = refused["detail"]
    assert (
        "architect" in detail and preflight.STORE_MODEL_ACTION in detail and STORE_MODEL in detail
    )
    assert "implicitDeny" in detail
    assert "business" not in detail and "developer" not in detail


def test_status_prints_the_store_model(tmp_path: Path) -> None:
    _account, harness, _ = _applied(tmp_path)
    deployer = harness.deployer(DeploymentState.load(harness.state_path))
    report = deployer.status()
    text = harness.text()
    assert f"status: store model {STORE_MODEL} (bedrock:InvokeModel, every runtime role)" in text
    assert "status: models " in text
    assert report["store_model_ids"] == [STORE_MODEL]


def test_a_hosted_run_says_substring_fallback() -> None:
    warning = (
        "2026-11-19T10:45:20 WARNING lorekeeper.mcp_server.server: Query embedding failed, "
        "falling back to substring: An error occurred (AccessDeniedException)\n"
    )
    out = io.StringIO()
    counter = server_stderr.RepeatCounter(out)
    counter.feed("INFO lorekeeper.storage.s3_storage: Found 150 spaces\n")
    counter.feed(warning)
    counter.feed(warning)
    counter.feed(warning)
    counter.close()
    lines = out.getvalue().splitlines()
    # The first warning is printed (it carries the cause); the repeats are counted.
    assert sum(server_stderr.FALLBACK_TEXT in line for line in lines) == 1
    assert lines[-1] == "store search: substring fallback 3 times in this session"
    assert server_stderr.fallback_line(3) == lines[-1]

    quiet = io.StringIO()
    silent = server_stderr.RepeatCounter(quiet)
    silent.feed("INFO lorekeeper.storage.s3_storage: Found 150 spaces\n")
    silent.close()
    assert "store search" not in quiet.getvalue()
