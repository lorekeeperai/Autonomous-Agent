"""Exit-criteria test: Lorekeeper grounding and authoring guidance feature.

Asserts the four feature-level invariants in one test function:

1. ROLE_GUIDANCE covers exactly the three authoring roles (business, architect_design, developer).
2. Every steering and example file named in ROLE_GUIDANCE exists on disk and is reproduced
   verbatim by guidance_section.
3. Every role tool scope is a subset of LOREKEEPER_READ_TOOLS.
4. preflight raises CorpusNotIngested when the repository list is empty.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from autonomous_agent.config import AUTHORING_ROLES
from autonomous_agent.grounding.guidance import (
    REPO_ROOT,
    ROLE_GUIDANCE,
    example_text,
    guidance_section,
    steering_text,
)
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    IMPLEMENTER_TOOLS,
    LOREKEEPER_READ_TOOLS,
    CorpusNotIngested,
    preflight,
)


@dataclass
class FakeTool:
    tool_name: str


def test_exit_criteria_grounding_guidance_scopes_and_preflight() -> None:
    """Checks grounding as a whole: roles, verbatim files, scope subsets, preflight refusal.

    1. ROLE_GUIDANCE covers exactly the three authoring roles and no others.
    2. Every file named in ROLE_GUIDANCE exists on disk, is non-empty, and is reproduced
       verbatim in the string returned by guidance_section.
    3. Every per-role tool scope (AUTHORITY_TOOLS, DEVELOPER_TOOLS, IMPLEMENTER_TOOLS) is a
       subset of LOREKEEPER_READ_TOOLS.
    4. preflight raises CorpusNotIngested when the repository list is empty.
    """
    # --- 1. ROLE_GUIDANCE covers exactly the three authoring roles ---
    assert set(ROLE_GUIDANCE) == set(
        AUTHORING_ROLES
    ), f"ROLE_GUIDANCE has keys {set(ROLE_GUIDANCE)!r}; expected {set(AUTHORING_ROLES)!r}"
    assert (
        "executer" not in ROLE_GUIDANCE
    ), "ROLE_GUIDANCE must not include 'executer' — it authors no document"

    # --- 2. Every named file exists, is non-empty, and is reproduced verbatim ---
    for role in AUTHORING_ROLES:
        guidance = ROLE_GUIDANCE[role]

        # Steering file
        steering_path = REPO_ROOT / guidance.steering_file
        assert steering_path.is_file(), (
            f"{role}: steering file {guidance.steering_file!r} is named in ROLE_GUIDANCE but "
            f"does not exist on disk"
        )
        steering_content = steering_path.read_text(encoding="utf-8").strip()
        assert steering_content, f"{role}: steering file {guidance.steering_file!r} is empty"

        # Example file
        example_path = REPO_ROOT / guidance.example_file
        assert example_path.is_file(), (
            f"{role}: example file {guidance.example_file!r} is named in ROLE_GUIDANCE but "
            f"does not exist on disk"
        )
        example_content = example_path.read_text(encoding="utf-8").strip()
        assert example_content, f"{role}: example file {guidance.example_file!r} is empty"

        # guidance_section reproduces both verbatim
        section = guidance_section(role)
        assert (
            steering_text(role).strip() in section
        ), f"{role}: steering file content is not reproduced verbatim in guidance_section"
        assert (
            example_text(role).strip() in section
        ), f"{role}: example file content is not reproduced verbatim in guidance_section"

    # --- 3. Every role scope is a subset of LOREKEEPER_READ_TOOLS ---
    assert AUTHORITY_TOOLS <= LOREKEEPER_READ_TOOLS, (
        f"AUTHORITY_TOOLS is not a subset of LOREKEEPER_READ_TOOLS; "
        f"extras: {AUTHORITY_TOOLS - LOREKEEPER_READ_TOOLS!r}"
    )
    assert DEVELOPER_TOOLS <= LOREKEEPER_READ_TOOLS, (
        f"DEVELOPER_TOOLS is not a subset of LOREKEEPER_READ_TOOLS; "
        f"extras: {DEVELOPER_TOOLS - LOREKEEPER_READ_TOOLS!r}"
    )
    assert IMPLEMENTER_TOOLS <= LOREKEEPER_READ_TOOLS, (
        f"IMPLEMENTER_TOOLS is not a subset of LOREKEEPER_READ_TOOLS; "
        f"extras: {IMPLEMENTER_TOOLS - LOREKEEPER_READ_TOOLS!r}"
    )

    # --- 4. preflight raises CorpusNotIngested on an empty repository list ---
    all_tools = [FakeTool(name) for name in LOREKEEPER_READ_TOOLS]
    with pytest.raises(CorpusNotIngested, match="no ingested spaces"):
        preflight(all_tools, list)
