"""The model-id preflight
probe - every resolved role id must be an ACTIVE inference profile (or, bare, an ACTIVE foundation
model) in the region, judged from one paginated `ListInferenceProfiles(typeEquals=SYSTEM_DEFINED)`;
an unreachable API is recorded, never refused.
"""

from __future__ import annotations

from typing import Any, ClassVar

from autonomous_agent.config import ROLE_MODEL_DEFAULTS, RoleModel
from autonomous_agent.model_probe import probe_role_models, refusal

HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
OPUS = "us.anthropic.claude-opus-5-5"
SONNET = "us.anthropic.claude-sonnet-5"
FABLE = "us.anthropic.claude-fable-5-2"  # the default model id
#: Every role defaults to one id, so the tests that need three distinct ids on
#: three pages, or two roles refused, name this mix explicitly.
MIX = {"business": HAIKU, "architect_design": OPUS, "developer": SONNET}


class FakeBedrock:
    """`list_inference_profiles(typeEquals=, nextToken=)` over pages, `list_foundation_models()`."""

    def __init__(
        self,
        pages: list[list[tuple[str, str]]],
        models: list[tuple[str, str]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.pages = pages
        self.models = models or []
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.model_calls = 0

    def list_inference_profiles(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        index = int(kwargs.get("nextToken") or 0)
        out: dict[str, Any] = {
            "inferenceProfileSummaries": [
                {
                    "inferenceProfileId": pid,
                    "inferenceProfileArn": f"arn:aws:bedrock:us-east-1:1:inference-profile/{pid}",
                    "status": status,
                    "type": "SYSTEM_DEFINED",
                }
                for pid, status in self.pages[index]
            ]
        }
        if index + 1 < len(self.pages):
            out["nextToken"] = str(index + 1)
        return out

    def list_foundation_models(self, **kwargs: Any) -> dict[str, Any]:
        self.model_calls += 1
        return {
            "modelSummaries": [
                {"modelId": mid, "modelLifecycle": {"status": status}}
                for mid, status in self.models
            ]
        }


def _models(**ids: str) -> dict[str, RoleModel]:
    return {role: RoleModel(id=model_id) for role, model_id in ids.items()}


def test_active_profiles_resolve() -> None:
    client = FakeBedrock(
        [[(HAIKU, "ACTIVE"), ("us.other", "ACTIVE")], [(OPUS, "ACTIVE")], [(SONNET, "ACTIVE")]]
    )
    result = probe_role_models(_models(**MIX), "us-east-1", client)
    assert result.ok is True
    assert result.resolved == MIX
    assert result.missing == {}
    assert refusal(result) is None
    # One logical call: every page, SYSTEM_DEFINED, the token carried; no foundation-model listing.
    assert [c.get("typeEquals") for c in client.calls] == ["SYSTEM_DEFINED"] * 3
    assert [c.get("nextToken") for c in client.calls] == [None, "1", "2"]
    assert client.model_calls == 0
    record = result.as_record()
    assert record["ok"] is True and record["region"] == "us-east-1"
    assert record["resolved"] == MIX and record["missing"] == {}
    assert "ListInferenceProfiles" in record["source"]

    # The defaults (every role on one id) resolve against one ACTIVE profile.
    fable = FakeBedrock([[(FABLE, "ACTIVE")]])
    result = probe_role_models(_models(**ROLE_MODEL_DEFAULTS), "us-east-1", fable)
    assert result.ok is True and result.resolved == dict(ROLE_MODEL_DEFAULTS)

    # A bare `anthropic.` id is judged by `list_foundation_models`.
    bare = FakeBedrock([[(OPUS, "ACTIVE")]], models=[("anthropic.claude-x-v1:0", "ACTIVE")])
    result = probe_role_models(
        _models(business="anthropic.claude-x-v1:0", architect_design=OPUS), "us-east-1", bare
    )
    assert result.ok is True and bare.model_calls == 1
    assert "ListFoundationModels" in result.source


def test_unresolvable_id_is_refused_in_three_lines() -> None:
    client = FakeBedrock([[(HAIKU, "ACTIVE"), (OPUS, "LEGACY")]])
    # Haiku set explicitly on Business keeps one role resolving and two refused;
    # the mix is named, the defaults being one id.
    result = probe_role_models(_models(**MIX), "eu-west-1", client)
    assert result.ok is False
    assert result.resolved == {"business": HAIKU}
    assert result.missing == {"architect_design": OPUS, "developer": SONNET}
    text = refusal(result)
    assert text is not None
    lines = text.split("\n")
    assert lines == [
        "model probe: 2 role model id(s) do not resolve in eu-west-1",
        (
            f"  architect_design: {OPUS} (not an ACTIVE inference profile); "
            f"developer: {SONNET} (not an ACTIVE inference profile)"
        ),
        "  set AA_MODEL_<ROLE> to an id listed by ListInferenceProfiles, or fix ROLE_MODEL_DEFAULTS",
    ]


def test_api_error_is_recorded_not_refused() -> None:
    class AccessDenied(Exception):
        response: ClassVar[dict[str, Any]] = {"Error": {"Code": "AccessDeniedException"}}

    client = FakeBedrock([], error=AccessDenied("no bedrock:ListInferenceProfiles"))
    result = probe_role_models(_models(**ROLE_MODEL_DEFAULTS), "us-east-1", client)
    assert result.ok is None
    assert "AccessDeniedException" in result.error
    assert refusal(result) is None, "the probe cannot judge: never a refusal on an unreachable API"
    record = result.as_record()
    assert record["ok"] is None and "AccessDeniedException" in record["error"]
    assert record["missing"] == {} and record["resolved"] == {}
