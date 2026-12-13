"""The design roles' fallback guidelines hold the three sections on the existing
architecture, data and interface conventions, said for the run's toolchain.

The steering file names one language, one web framework, one validation library and one
application's routes and files. The guidelines the Architect and its segment agents fall back to
keep the instructions of those sections - where a route and a data access go, the standard
library before a new dependency, the validation library a service already uses,
resource-oriented routes, one status code per outcome - each under its own heading, with no
toolchain named but the run's.
"""

from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import (
    FALLBACK_DROPPED_SECTIONS,
    FALLBACK_REWRITTEN_SECTIONS,
    FALLBACK_TOOLCHAIN_LINE,
    build_roles,
    child_fallback_guidelines,
    fallback_facts,
    fallback_guidelines,
)
from autonomous_agent.toolchain import MAVEN, NODE

_SECTIONS = (
    "## Respect the existing architecture",
    "## Model data explicitly",
    "## Design the API to convention",
)
#: What the steering file names that is one toolchain's or one application's.
_FOREIGN = (
    "Python",
    "Pydantic",
    "FastAPI",
    "pytest",
    "app/",
    "Field(",
    "reviews",
    "rating",
    "/products/",
    "the demo",
)
#: The guidance of the three sections, one phrase per sentence the file holds.
_GUIDANCE = (
    # Respect the existing architecture
    "Reuse the patterns, the layering and the storage of each service you change",
    "a route goes where the service declares its routes",
    "data access where its data access lives",
    "on the storage it already uses",
    "Add no framework, database or dependency unless a requirement demands it",
    "standard library first, then what is already there",
    # Model data explicitly
    "Request and response schemas are models of the validation library the service already uses",
    "validated at the API boundary, never deep in the logic",
    "Precise types and constraints",
    "so invalid input is rejected structurally",
    # Design the API to convention
    "RESTful, resource-oriented routes",
    "The status codes the service already returns, one per outcome",
    "created, read, missing, invalid",
    "Response shapes consistent with the endpoints that exist",
)


def _section(text: str, heading: str) -> str:
    return text.split(f"{heading}\n", 1)[1].split("\n## ", 1)[0]


def _bullets(section: str) -> int:
    return sum(1 for line in section.splitlines() if line.startswith("- "))


def _flat(text: str) -> str:
    return " ".join(text.split())


def _built(tmp_path: Path, **env: str) -> Any:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1",
            **env,
        }
    )
    return build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=new_run(settings, "r1"),
        require_sandbox=False,
        lorekeeper_full_scope=True,
    )


def test_the_architects_fallback_holds_the_three_sections_for_the_runs_toolchain() -> None:
    file = steering_text("architect_design")
    assert tuple(FALLBACK_REWRITTEN_SECTIONS["architect_design"]) == _SECTIONS
    assert FALLBACK_DROPPED_SECTIONS["architect_design"] == ()
    for toolchain in (MAVEN, NODE, None):
        text = fallback_guidelines("architect_design", toolchain)
        flat = _flat(text)
        # Each section is under its own heading, in the file's order, before
        # the sections that hold for any toolchain.
        places = [text.index(f"{heading}\n") for heading in _SECTIONS]
        assert places == sorted(places)
        assert places[-1] < text.index("## Make error handling part of the design")
        assert "## Architecture, data and API" not in text
        for heading in _SECTIONS:
            # No section holds fewer instructions than the file's.
            assert _bullets(_section(text, heading)) >= _bullets(_section(file, heading)), heading
        for phrase in _GUIDANCE:
            assert phrase in flat, phrase
        for word in _FOREIGN:
            assert word not in text, word
        # The file said what the service is built with; the guidelines say what the run is.
        first = _section(text, _SECTIONS[0])
        named = "This run builds with"
        if toolchain is None:
            assert named not in text
        else:
            assert FALLBACK_TOOLCHAIN_LINE["architect_design"].format(name=toolchain.name) in first
            assert text.count(named) == 1
        # Everything else is the file's, word for word.
        for heading in (
            "## Make error handling part of the design",
            "## Keep it simple and testable",
            "## What each field carries",
        ):
            assert _section(text, heading).strip() == _section(file, heading).strip(), heading
        assert text.startswith(file.split(_SECTIONS[0], 1)[0])


def test_nothing_else_of_any_role_moved() -> None:
    # Business's text is the file with one example's noun changed.
    file = steering_text("business")
    business = fallback_guidelines("business", MAVEN)
    assert business == fallback_guidelines("business", None)
    assert business.strip() == file.replace("1,000 reviews", "1,000 items").strip()
    assert FALLBACK_REWRITTEN_SECTIONS.get("business", {}) == {}
    # A child's fallback is not a design role's. The whole-run Developer's
    # sections are rewritten the way the Architect's are, under its own file's headings.
    for toolchain in (MAVEN, NODE, None):
        assert "## Code, tests and done" in child_fallback_guidelines(toolchain)
        assert "## Code, tests and done" not in fallback_guidelines("developer", toolchain)
    assert set(FALLBACK_REWRITTEN_SECTIONS) == {"architect_design", "developer"}
    assert not set(FALLBACK_REWRITTEN_SECTIONS["developer"]) & set(_SECTIONS)


def test_the_architect_and_its_segment_agents_are_built_with_the_sections(tmp_path: Path) -> None:
    for name in ("maven", "node"):
        roles = _built(tmp_path / name, AA_TOOLCHAIN=name)
        expected = fallback_guidelines("architect_design", MAVEN if name == "maven" else NODE)
        for agent in (roles.architect_design, roles.architect_segment_factory(1)):
            prompt = agent.system_prompt or ""
            assert expected.strip() in prompt
            fallback = prompt.split("## Fallback guidelines", 1)[1].split("\n## Example", 1)[0]
            for heading in _SECTIONS:
                assert f"{heading}\n" in fallback, heading
            assert f"This run builds with `{name}`" in fallback
            for word in _FOREIGN:
                assert word not in fallback, word


def test_the_settings_event_says_what_was_rewritten() -> None:
    facts = fallback_facts("architect_design", NODE)
    assert facts["fallback_sections_dropped"] == []
    assert facts["fallback_sections_rewritten"] == list(_SECTIONS)
    assert facts["fallback_toolchain"] == "node"
    text = fallback_guidelines("architect_design", NODE)
    assert facts["fallback_chars"] == len(text)
    assert facts["fallback_chars_cut"] == len(steering_text("architect_design")) - len(text)
    assert fallback_facts("business", NODE)["fallback_sections_rewritten"] == []
    # The whole-run Developer's three are rewritten too.
    assert len(fallback_facts("developer", NODE)["fallback_sections_rewritten"]) == 3
