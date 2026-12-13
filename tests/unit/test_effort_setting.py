"""The reasoning budget per role: `RoleModel.effort` and the `output_config` it puts on the wire.

The one reasoning budget the model takes on Bedrock is
`additionalModelRequestFields.output_config.effort` (a top-level `effort` is refused,
`thinking.type.enabled`/`budget_tokens` is refused), so the setting is a word on the per-role ladder
and the request is unchanged by a byte while it is unset.
"""

from __future__ import annotations

from typing import Any

import pytest

from autonomous_agent.config import (
    DEFAULT_EFFORT,
    EFFORT_ENV,
    EFFORT_LEVELS,
    ROLE_EFFORT_DEFAULTS,
    ROLE_TIERS,
    THINKING_DISPLAY_ENV,
    RoleModel,
    resolve_models,
)

#: The tier variables, not the session model - `ROLE_MODEL_DEFAULTS` sits above the session model, and
#: "m" is an effort-capable (unknown) family on every role.
_ENV = {"AA_AUTHORITY_MODEL": "m", "AA_IMPLEMENTER_MODEL": "m"}


def _comparable(kwargs: dict[str, Any]) -> dict[str, Any]:
    """`kwargs` with the botocore `Config` - which compares by identity - replaced by its one setting."""
    return {
        k: (v.read_timeout if k == "boto_client_config" else v)  # type: ignore[union-attr]
        for k, v in kwargs.items()
    }


def test_effort_resolves_on_the_ladder_and_defaults_to_unset() -> None:
    """`AA_EFFORT_<ROLE>` → `[models.<role>] effort` → `AA_EFFORT` → `[models] effort` → `""`.

    Each case asserts a second role too, so a pass cannot be one source wearing another's name -
    the shape of the `thinking_display` test this ladder copies.
    """
    assert DEFAULT_EFFORT == ""
    assert EFFORT_LEVELS == ("low", "medium", "high", "xhigh", "max")

    unset = resolve_models(_ENV, {})
    for role in ROLE_TIERS:
        # The last rung is `ROLE_EFFORT_DEFAULTS`, `""` for a role absent from it.
        assert unset[role].effort == ROLE_EFFORT_DEFAULTS.get(role, ""), role
    assert RoleModel(id="m").effort == ""

    # The per-role rung is `high`, distinct from every role's default `medium`.
    per_role_env = resolve_models({**_ENV, f"{EFFORT_ENV}_ARCHITECT_DESIGN": "high"}, {})
    assert per_role_env["architect_design"].effort == "high"
    assert per_role_env["developer"].effort == "medium"  # its role default

    per_role_file = resolve_models(_ENV, {"models": {"architect_design": {"effort": "low"}}})
    assert per_role_file["architect_design"].effort == "low"
    assert per_role_file["business"].effort == "medium"  # its role default

    global_env = resolve_models({**_ENV, EFFORT_ENV: "high"}, {})
    assert all(model.effort == "high" for model in global_env.values())

    file_default = resolve_models(_ENV, {"models": {"effort": "xhigh"}})
    assert all(model.effort == "xhigh" for model in file_default.values())

    # Every rung beats the one below it, in one resolution.
    ladder = resolve_models(
        {**_ENV, f"{EFFORT_ENV}_DEVELOPER": "max", EFFORT_ENV: "low"},
        {
            "models": {
                "effort": "xhigh",
                "developer": {"effort": "high"},
                "business": {"effort": "medium"},
            }
        },
    )
    assert ladder["developer"].effort == "max"  # per-role env over per-role file
    assert ladder["business"].effort == "medium"  # per-role file over the global env
    assert ladder["architect_design"].effort == "low"  # global env over the file default

    # Case and surrounding space do not matter; an empty value is unset, not an error.
    assert resolve_models({**_ENV, EFFORT_ENV: " Medium "}, {})["business"].effort == "medium"
    # An empty value falls to the role default (Business's is `medium`).
    assert resolve_models({**_ENV, EFFORT_ENV: ""}, {})["business"].effort == (
        ROLE_EFFORT_DEFAULTS["business"]
    )


def test_kwargs_send_output_config_only_when_effort_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset → the plain request, byte for byte; set → `output_config` beside `thinking`, and alone
    when the `thinking` field is off."""
    # The request a role with nothing set builds, pinned in full: `read_timeout` is the floor
    # `thinking_read_timeout_floor` gives, and `additional_request_fields` holds the `thinking` entry
    # alone. Measured on `business` at the role default ceiling of 80,000
    # (`DEFAULT_MAX_TOKENS_BY_ROLE`) and its 1,454 s floor; Business has a default effort (`medium`), so
    # the test takes it out of the table to keep a role with none.
    monkeypatch.delitem(ROLE_EFFORT_DEFAULTS, "business")
    before = _comparable(resolve_models(_ENV, {})["business"].kwargs("us-east-1"))
    assert before == {
        "model_id": "m",
        "region_name": "us-east-1",
        "max_tokens": 80000,
        "boto_client_config": 1454,
        "additional_request_fields": {"thinking": {"type": "adaptive", "display": "summarized"}},
        "cache_config": before["cache_config"],
        "cache_tools": "default",
    }
    assert "output_config" not in before["additional_request_fields"]

    for level in EFFORT_LEVELS:
        fields = RoleModel(id="m", effort=level).kwargs("us-east-1")["additional_request_fields"]
        assert fields == {
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": level},
        }, level

    # Nothing else about the request moves: the keys and the other values are the same.
    with_effort = _comparable(
        resolve_models({**_ENV, EFFORT_ENV: "low"}, {})["business"].kwargs("us-east-1")
    )
    assert set(with_effort) == set(before)
    assert {k: v for k, v in with_effort.items() if k != "additional_request_fields"} == {
        k: v for k, v in before.items() if k != "additional_request_fields"
    }

    # The field is built when *either* of its two entries is set.
    alone = RoleModel(id="m", effort="low", thinking_display="").kwargs("us-east-1")
    assert alone["additional_request_fields"] == {"output_config": {"effort": "low"}}
    neither = RoleModel(id="m", thinking_display="").kwargs("us-east-1")
    assert "additional_request_fields" not in neither

    # Through the ladder, the role that was set and only that role.
    resolved = resolve_models(
        {**_ENV, f"{EFFORT_ENV}_ARCHITECT_DESIGN": "high", THINKING_DISPLAY_ENV: "omitted"}, {}
    )
    assert resolved["architect_design"].kwargs("us-east-1")["additional_request_fields"] == {
        "thinking": {"type": "adaptive", "display": "omitted"},
        "output_config": {"effort": "high"},
    }
    assert resolved["developer"].kwargs("us-east-1")["additional_request_fields"] == {
        "thinking": {"type": "adaptive", "display": "omitted"},
        "output_config": {"effort": "medium"},  # its role default
    }


def test_a_misspelled_effort_raises_naming_the_variable() -> None:
    """Anything outside `EFFORT_LEVELS` raises and names its source; a typo must not fall through to
    "send nothing" with nothing about the run looking wrong."""
    for bad in ("mediun", "extra-high", "1", "true", "off"):
        with pytest.raises(ValueError, match=rf"^{EFFORT_ENV} must be one of .*{bad}"):
            resolve_models({**_ENV, EFFORT_ENV: bad}, {})
    with pytest.raises(ValueError, match=rf"^{EFFORT_ENV}_DEVELOPER must be one of"):
        resolve_models({**_ENV, f"{EFFORT_ENV}_DEVELOPER": "hgih"}, {})
    with pytest.raises(ValueError, match=r"^\[models\.business\] effort must be one of"):
        resolve_models(_ENV, {"models": {"business": {"effort": "loww"}}})
    with pytest.raises(ValueError, match=r"^\[models\] effort must be one of"):
        resolve_models(_ENV, {"models": {"effort": "maximum"}})
    with pytest.raises(ValueError, match=r"^\[models\] effort must be a string"):
        resolve_models(_ENV, {"models": {"effort": 3}})
