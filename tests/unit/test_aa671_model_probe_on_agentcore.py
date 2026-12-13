"""The model probe judges on AgentCore, or says why it cannot.

The orchestrator policy the deploy plan renders grants the two listings the probe reads
(`bedrock:ListInferenceProfiles` among them), and a denied probe records `not_applicable` with
the reason, so a missing permission does not read as an outage.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.config import RoleModel
from autonomous_agent.harness.arm_run import model_probe_line
from autonomous_agent.model_probe import (
    MODEL_PROBE_ACTIONS,
    probe_role_models,
    probe_with_factory,
    refusal,
)
from tests.unit.test_agentcore_builders_runtime import _policy_for, _with_action
from tests.unit.test_model_probe import FakeBedrock

MODEL = "us.vendor.model-one"
MODELS = {"business": RoleModel(id=MODEL)}


class _Denied(Exception):
    def __init__(self, code: str = "AccessDeniedException") -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code, "Message": "not authorized"}}


def test_the_orchestrator_policy_grants_the_probes_listings() -> None:
    assert "bedrock:ListInferenceProfiles" in MODEL_PROBE_ACTIONS
    policy = _policy_for("orchestrator")
    for action in MODEL_PROBE_ACTIONS:
        (statement,) = _with_action(policy, action)
        assert statement["Effect"] == "Allow" and statement["Resource"] == "*"
        assert statement["Sid"] == "ModelProbe"
    # The role runtimes probe nothing.
    for runtime in ("business", "architect", "developer", "arm"):
        assert _with_action(_policy_for(runtime), "bedrock:ListInferenceProfiles") == []


def test_a_denied_probe_records_not_applicable_with_the_reason() -> None:
    result = probe_role_models(MODELS, "us-east-1", FakeBedrock([], error=_Denied()))
    record = result.as_record()
    assert record["ok"] is None, "a probe that could not ask judges nothing"
    reason = record["not_applicable"]
    assert "AccessDenied" in reason and "bedrock:ListInferenceProfiles" in reason
    assert "deploy apply" in reason
    assert refusal(result) is None, "never a refusal"
    line = model_probe_line(record)
    assert line.startswith("model probe: not applicable (") and "recorded, not refused" in line

    # A factory that is denied (no client at all) reads the same way.
    def factory() -> Any:
        raise _Denied("AccessDenied")

    assert "not_applicable" in probe_with_factory(MODELS, "us-east-1", factory).as_record()


def test_another_error_stays_not_judged_and_a_judged_probe_carries_no_reason() -> None:
    outage = probe_role_models(MODELS, "us-east-1", FakeBedrock([], error=RuntimeError("down")))
    record = outage.as_record()
    assert record["ok"] is None and "not_applicable" not in record
    assert model_probe_line(record).startswith("model probe: not judged (")
    judged = probe_role_models(MODELS, "us-east-1", FakeBedrock([[(MODEL, "ACTIVE")]]))
    record = judged.as_record()
    assert record["ok"] is True and "not_applicable" not in record
    assert model_probe_line(record) == "model probe: 1 role model id(s) ACTIVE in us-east-1"
