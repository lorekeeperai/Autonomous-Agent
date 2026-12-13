"""A steering file that does not hold a heading the fallback rewrites or drops is reported when the
role is built, and a whole-run Developer reads its steering file's three sections.

(1) The fallback guidelines of a role are made from its steering file by heading. A heading the
file does not hold is named in `fallback_sections_missing` on the role's `role`/`settings`
event (a child's `child_start`), and the build logs a warning. The role is still built.

(2) The whole-run Developer - the label `developer`, a run without fan-out - reads the file's
three sections on coding standards, testing and done, under the file's headings, each
instruction said for whatever the code it changes is built with. A fan-out child reads three
lines in their place; the integration pass and the test preflight read no fallback guidelines.
"""

import logging
from pathlib import Path
from typing import Any

import pytest
from strands.hooks import BeforeModelCallEvent

from autonomous_agent.config import INTEGRATION_LABEL, Settings
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.role_settings import FALLBACK_FIELDS, RoleSettingsRecorder
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import (
    CHILD_FALLBACK_DROPPED_SECTIONS,
    CHILD_FALLBACK_GENERAL,
    FALLBACK_DROPPED_SECTIONS,
    FALLBACK_REWRITTEN_SECTIONS,
    FALLBACK_TOOLCHAIN_LINE,
    _child_authoring_prompt,
    build_roles,
    child_brief_facts,
    child_fallback_guidelines,
    fallback_facts,
    fallback_guidelines,
    fallback_sections_missing,
)
from autonomous_agent.toolchain import MAVEN, NODE

_DESIGN_SECTIONS = (
    "## Respect the existing architecture",
    "## Model data explicitly",
    "## Design the API to convention",
)
_DEVELOPER_SECTIONS = (
    "## Coding standards for this project",
    "## Testing",
    "## Definition of done",
)
#: What the Developer's steering file names that is one toolchain's or one application's.
_FOREIGN = (
    "Python",
    "Pydantic",
    "FastAPI",
    "pytest",
    "TestClient",
    "uvicorn",
    "app/",
    "rating",
    "reviews",
    "product",
)
#: The instructions of the three sections, one phrase per bullet the file holds.
_INSTRUCTIONS = (
    # Coding standards
    "its typing in full on every function",
    "Validate input with the models of the validation library the service already uses",
    "not hand-written `if` checks",
    "Follow the existing layout",
    "no web-framework or HTTP concern inside the storage layer",
    "Match the surrounding code: naming, docstrings, import order",
    # Testing
    "The test tooling the code you change already uses",
    "Happy path **and** the unhappy paths the requirements name",
    "after each task",
    "fix a failure before starting the next",
    # Definition of done
    "Every task ticked and traced to the criteria it discharges",
    "every story left short accounted for",
    "The tests pass and the service still starts",
    "No dead code, no TODO left behind, no unused dependency added",
)


def _section(text: str, heading: str) -> str:
    return text.split(f"{heading}\n", 1)[1].split("\n## ", 1)[0]


def _bullets(section: str) -> int:
    return sum(1 for line in section.splitlines() if line.startswith("- "))


def _flat(text: str) -> str:
    return " ".join(text.split())


def _built(tmp_path: Path, **env: str) -> tuple[Any, Any]:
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
    ledger = new_run(settings, "r1")
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
    )
    return roles, ledger


def _facts(agent: Any) -> dict[str, Any]:
    (recorder,) = [
        provider
        for entry in agent.hooks._registered_callbacks.get(BeforeModelCallEvent, [])
        if isinstance(provider := getattr(entry.callback, "__self__", None), RoleSettingsRecorder)
    ]
    return dict(recorder.facts)


def _renamed(monkeypatch: pytest.MonkeyPatch, role: str, heading: str) -> None:
    def text(asked: str) -> str:
        real = steering_text(asked)
        return real.replace(f"{heading}\n", f"{heading} (renamed)\n") if asked == role else real

    monkeypatch.setattr(factory, "steering_text", text)


# -- (1) a heading the steering file does not hold ------------------------------------------


def test_the_steering_files_hold_every_heading_the_fallbacks_are_made_by() -> None:
    assert tuple(FALLBACK_REWRITTEN_SECTIONS["architect_design"]) == _DESIGN_SECTIONS
    assert tuple(FALLBACK_REWRITTEN_SECTIONS["developer"]) == _DEVELOPER_SECTIONS
    assert CHILD_FALLBACK_DROPPED_SECTIONS == _DEVELOPER_SECTIONS
    for role in ("business", "architect_design", "developer"):
        lines = steering_text(role).split("\n")
        for heading in (
            *FALLBACK_DROPPED_SECTIONS[role],
            *FALLBACK_REWRITTEN_SECTIONS.get(role, {}),
        ):
            assert heading in lines, (role, heading)
        assert fallback_sections_missing(role) == []
        for toolchain in (MAVEN, None):
            assert fallback_facts(role, toolchain)["fallback_sections_missing"] == []
    assert child_brief_facts(MAVEN)["fallback_sections_missing"] == []
    assert "fallback_sections_missing" in FALLBACK_FIELDS
    assert tuple(fallback_facts("architect_design", MAVEN)) == FALLBACK_FIELDS


@pytest.mark.parametrize(
    ("role", "heading"),
    [("architect_design", _DESIGN_SECTIONS[0]), ("developer", _DEVELOPER_SECTIONS[1])],
)
def test_a_renamed_heading_is_named_and_the_guidelines_are_still_made(
    role: str,
    heading: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    whole = fallback_guidelines(role, MAVEN)
    _renamed(monkeypatch, role, heading)
    assert fallback_sections_missing(role) == [heading]
    with caplog.at_level(logging.WARNING, logger=factory.__name__):
        text = fallback_guidelines(role, MAVEN)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert heading in warnings[0] and role in warnings[0]
    # No raise: the guidelines are made, the other sections rewritten, the toolchain named once.
    assert f"{heading} (renamed)\n" in text
    for other in FALLBACK_REWRITTEN_SECTIONS[role]:
        if other != heading:
            assert _section(text, other) == _section(whole, other), other
    assert text.count("This run builds with `maven`") == 1
    facts = fallback_facts(role, MAVEN)
    assert facts["fallback_sections_missing"] == [heading]
    assert facts["fallback_sections_rewritten"] == list(FALLBACK_REWRITTEN_SECTIONS[role])
    assert facts["fallback_chars"] == len(text)


def test_a_renamed_heading_reaches_the_settings_event_and_the_role_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    roles, _ = _built(tmp_path / "whole")
    for agent in (roles.business, roles.architect_design, roles.developer):
        assert _facts(agent)["fallback_sections_missing"] == [], agent.name
    _renamed(monkeypatch, "architect_design", _DESIGN_SECTIONS[2])
    with caplog.at_level(logging.WARNING, logger=factory.__name__):
        roles, _ = _built(tmp_path / "renamed")
    assert _facts(roles.architect_design)["fallback_sections_missing"] == [_DESIGN_SECTIONS[2]]
    assert _facts(roles.business)["fallback_sections_missing"] == []
    assert _facts(roles.developer)["fallback_sections_missing"] == []
    assert any(_DESIGN_SECTIONS[2] in r.getMessage() for r in caplog.records)
    assert f"{_DESIGN_SECTIONS[2]} (renamed)" in (roles.architect_design.system_prompt or "")


def test_a_childs_renamed_heading_is_on_its_start_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _renamed(monkeypatch, "developer", _DEVELOPER_SECTIONS[0])
    assert child_brief_facts(MAVEN)["fallback_sections_missing"] == [_DEVELOPER_SECTIONS[0]]
    with caplog.at_level(logging.WARNING, logger=factory.__name__):
        roles, ledger = _built(tmp_path)
        roles.developer_factory("S-1", ["svc-a/src"])
    event = next(e for e in read_trace(ledger) if e.get("phase") == "child_start")
    assert event["fallback_sections_missing"] == [_DEVELOPER_SECTIONS[0]]
    assert any(_DEVELOPER_SECTIONS[0] in r.getMessage() for r in caplog.records)


# -- (2) the whole-run Developer ------------------------------------------------------------


def test_the_whole_run_developers_fallback_holds_its_files_three_sections() -> None:
    file = steering_text("developer")
    assert FALLBACK_DROPPED_SECTIONS["developer"] == ()
    for toolchain in (MAVEN, NODE, None):
        text = fallback_guidelines("developer", toolchain)
        flat = _flat(text)
        places = [text.index(f"{heading}\n") for heading in _DEVELOPER_SECTIONS]
        assert places == sorted(places)
        assert "## Code, tests and done" not in text
        for heading in _DEVELOPER_SECTIONS:
            # No section holds fewer instructions than the file's.
            assert _bullets(_section(text, heading)) >= _bullets(_section(file, heading)), heading
        for phrase in _INSTRUCTIONS:
            assert phrase in flat, phrase
        for word in _FOREIGN:
            assert word not in text, word
        first = _section(text, _DEVELOPER_SECTIONS[0])
        if toolchain is None:
            assert "This run builds with" not in text
        else:
            assert FALLBACK_TOOLCHAIN_LINE["developer"].format(name=toolchain.name) in first
            assert text.count("This run builds with") == 1
        # What the file says for any toolchain is the file's, word for word.
        shape = "## Shape of a good task list"
        assert _section(text, shape).strip() == _section(file, shape).strip()
        assert text.startswith(file.split(_DEVELOPER_SECTIONS[0], 1)[0])
        # More than a child reads, by the three sections.
        assert len(text) - len(child_fallback_guidelines(toolchain)) > 500
    assert len(fallback_guidelines("developer", MAVEN)) == 1_986
    assert len(fallback_guidelines("developer", None)) == 1_896


def test_a_child_reads_what_it_read_and_no_other_label_reads_a_fallback(tmp_path: Path) -> None:
    # The child's text: the file without the three sections, the three lines.
    for toolchain in (MAVEN, NODE, None):
        text = child_fallback_guidelines(toolchain)
        for heading in _DEVELOPER_SECTIONS:
            assert heading not in text
        assert CHILD_FALLBACK_GENERAL in text
        assert child_fallback_guidelines(toolchain) in _child_authoring_prompt(toolchain)
    assert len(child_fallback_guidelines(MAVEN)) == 1_327
    assert len(child_fallback_guidelines(None)) == 1_237

    roles, _ = _built(tmp_path)
    whole = roles.developer.system_prompt or ""
    child = roles.developer_factory("S-1", ["svc-a/src"]).system_prompt or ""
    assert roles.developer.name == "developer"
    assert fallback_guidelines("developer", MAVEN).strip() in whole
    assert child_fallback_guidelines(MAVEN) not in whole
    assert child_fallback_guidelines(MAVEN) in child
    for heading in _DEVELOPER_SECTIONS:
        assert f"{heading}\n" in whole, heading
        assert f"{heading}\n" not in child, heading
    for word in _FOREIGN[:7]:
        fallback = whole.split("## Fallback guidelines", 1)[1].split("\n## Example", 1)[0]
        assert word not in fallback, word
    # The integration pass and the preflight are briefed without the guidelines.
    assert roles.integration.name == INTEGRATION_LABEL
    for agent in (roles.integration, roles.test_preflight.agent):
        prompt = agent.system_prompt or ""
        assert "## Fallback guidelines" not in prompt, agent.name
        for heading in _DEVELOPER_SECTIONS:
            assert heading not in prompt, (agent.name, heading)
    # The whole-run Developer's event says what it reads; nothing is dropped from it.
    facts = _facts(roles.developer)
    assert facts["fallback_sections_dropped"] == []
    assert facts["fallback_sections_rewritten"] == list(_DEVELOPER_SECTIONS)
    assert facts["fallback_chars"] == len(fallback_guidelines("developer", MAVEN))
    assert child_brief_facts(MAVEN)["fallback_sections_dropped"] == list(_DEVELOPER_SECTIONS)
