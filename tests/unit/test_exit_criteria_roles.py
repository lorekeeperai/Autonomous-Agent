"""Artifact contracts and role agents, in one test.

One consolidated assertion:
- A plan-only `build_roles` yields three authoring agents and no Executer.
- The Developer's tool set contains no write tool (`WRITE_TOOL`).
- No authority role (business, architect_design) carries a path-taking tool.
- Every authoring output model in `ROLE_OUTPUT_MODELS` requires a `GuidanceRecord` field.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.contracts import GuidanceRecord
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import (
    ROLE_OUTPUT_MODELS,
    WRITE_TOOL,
    build_roles,
)


def _settings(tmp_path: Path) -> Settings:
    """Settings with both configuration sources pinned for plan-only mode."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "0",
        }
    )


def test_exit_criteria_roles_plan_only_build_and_contracts(tmp_path: Path) -> None:
    """Plan-only shape, no write tool, no authority path tool, guidance required.

    Four properties in one test:

    1. A plan-only `build_roles` yields exactly three authoring agents and no Executer.
    2. The Developer's tool registry contains no write tool (`WRITE_TOOL`).
    3. No authority role (business, architect_design) carries the write/path-taking tool.
    4. Every authoring output model in `ROLE_OUTPUT_MODELS` (RequirementSet, Design, TaskPlan)
       declares a `guidance` field typed as `GuidanceRecord` (or `GuidanceRecord | None`).
    """
    settings = _settings(tmp_path)
    assert settings.implement_code is False

    ledger = new_run(settings, "exit-criteria-r1")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)

    # 1. Three authoring agents, no Executer.
    assert roles.business is not None, "business agent must be present"
    assert roles.architect_design is not None, "architect_design agent must be present"
    assert roles.developer is not None, "developer agent must be present"
    assert roles.integration is None, "plan-only build must not include an Executer"

    # 2. Developer's tool set contains no write tool.
    assert (
        WRITE_TOOL.tool_name not in roles.developer.tool_registry.registry
    ), "a plan-only Developer must not carry the write tool in its registry"

    # 3. No authority role carries a path-taking tool (WRITE_TOOL).
    for label, agent in (
        ("business", roles.business),
        ("architect_design", roles.architect_design),
    ):
        assert (
            WRITE_TOOL.tool_name not in agent.tool_registry.registry
        ), f"authority role {label!r} must not carry the write/path-taking tool"

    # 4. Every authoring output model requires a GuidanceRecord field.
    # The authoring roles are the three non-executer roles; IntegrationReport is excluded.
    authoring_models = {
        role: model for role, model in ROLE_OUTPUT_MODELS.items() if role != "executer"
    }
    assert set(authoring_models) == {
        "business",
        "architect_design",
        "developer",
    }, "expected exactly the three authoring roles"
    for role, model in authoring_models.items():
        fields = model.model_fields
        assert (
            "guidance" in fields
        ), f"authoring output model {model.__name__!r} for role {role!r} must declare a guidance field"
        annotation = fields["guidance"].annotation
        # Accept both `GuidanceRecord` and `GuidanceRecord | None` (Optional).
        # Both mean the model schema carries a GuidanceRecord; the optional form is used by
        # RequirementSet (mandatory when status="validated", None when "blocked").
        origin = getattr(annotation, "__origin__", None)
        if origin is not None:
            # Union type — check GuidanceRecord is one of the args.
            args = annotation.__args__
            assert (
                GuidanceRecord in args
            ), f"{model.__name__}.guidance annotation {annotation!r} does not include GuidanceRecord"
        else:
            assert (
                annotation is GuidanceRecord
            ), f"{model.__name__}.guidance annotation {annotation!r} is not GuidanceRecord"
