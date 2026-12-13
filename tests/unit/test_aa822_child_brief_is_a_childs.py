"""A child's brief says what a child is, and its fallback guidelines name the run's
toolchain or none.

A fan-out child's system prompt does not carry the whole-run Developer's sentences its slice
section contradicts - it runs once and is the only Developer of the run, its plan is for the whole
design and must cover every story, the scope is every story in the delivery order - and states
the delivery rule for one story. Its fallback guidelines keep the sections that hold for any
toolchain and name the run's toolchain, never another. The whole-run Developer's brief keeps
every sentence.
"""

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import GuidanceRecord
from autonomous_agent.grounding.guidance import (
    ROLE_GUIDANCE,
    guidance_findings,
    guidance_section,
    steering_text,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import (
    CHILD_BRIEF_EDITS,
    CHILD_FALLBACK_DROPPED_SECTIONS,
    _authoring_prompt,
    _child_authoring_prompt,
    _developer_run_section,
    build_roles,
    child_fallback_guidelines,
    fallback_guidelines,
    load_prompt,
)
from autonomous_agent.toolchain import MAVEN, NODE

_WHOLE_RUN = (
    "You run **once**, and you are the only Developer in this run.",
    "implementation plan for the whole design.",
    "Cover the whole design.",
    (
        "Your input's `delivery.order` lists every story of the design in build order, and this "
        "run's scope is every one of them. Build them in that order; stop only at a story boundary."
    ),
)
#: What the steering file names that is one toolchain's.
_OTHER_TOOLCHAIN = ("Python", "Pydantic", "FastAPI", "pytest", "TestClient", "uvicorn", "app/")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _built(tmp_path: Path, **env: str) -> tuple[Any, Any, Any]:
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
    return roles.developer, roles.developer_factory("S-1", ["svc-a/src"]), ledger


def _fallback(prompt: str) -> str:
    return prompt.split("## Fallback guidelines", 1)[1].split("\n# This run", 1)[0]


def test_a_childs_brief_holds_no_sentence_its_slice_contradicts(tmp_path: Path) -> None:
    whole, child, ledger = _built(tmp_path)
    whole_prompt, prompt = _flat(whole.system_prompt or ""), _flat(child.system_prompt or "")
    for sentence in _WHOLE_RUN:
        assert sentence in whole_prompt, sentence
        assert sentence not in prompt, sentence
    assert "only Developer" not in prompt and "every story of the design" not in prompt
    # What the slice says stands, once, and the delivery rule is stated for one story.
    assert "You are **one of several Developer agents on this run**" in prompt
    assert prompt.count("**Delivery.**") == 1
    assert "**Delivery.** Your scope is your story." in prompt
    # The two records the validator and the report read are still asked for.
    delivery = prompt.split("**Delivery.**", 1)[1]
    for kept in ("`unfinished`", "`budget`", "`deviations`", "`design_said`", "S-5 test_plan[3]"):
        assert kept in delivery, kept
    assert "the plan is refused when" in delivery
    # The rest of the brief is the Developer's.
    for section in ("## What you emit", "## The task list", "## Blast radius — a mandatory step"):
        assert section in prompt, section
    assert "The design's stories, its integration points" in prompt
    assert "implementation plan for your story." in prompt

    event = next(e for e in read_trace(ledger) if e.get("phase") == "child_start")
    assert event["brief_edits"] == [label for label, _, _ in CHILD_BRIEF_EDITS] + ["delivery"]
    assert event["fallback_sections_dropped"] == list(CHILD_FALLBACK_DROPPED_SECTIONS)
    assert event["fallback_toolchain"] == "maven"
    assert event["system_prompt_chars"] == len(child.system_prompt or "")


def test_the_fallback_guidelines_name_the_runs_toolchain_or_nothing(tmp_path: Path) -> None:
    whole, child, _ = _built(tmp_path)
    # The whole-run Developer's fallback names no other toolchain and holds the steering file's
    # three sections, rewritten; the short text is a child's.
    assert child_fallback_guidelines(MAVEN) not in (whole.system_prompt or "")
    assert fallback_guidelines("developer", MAVEN).strip() in (whole.system_prompt or "")
    for word in _OTHER_TOOLCHAIN:
        assert word not in fallback_guidelines("developer", MAVEN), word
    fallback = _fallback(child.system_prompt or "")
    for word in _OTHER_TOOLCHAIN:
        assert word in steering_text("developer"), word
        assert word not in fallback, word
    # What holds for any toolchain stays, word for word.
    shape = steering_text("developer").split("## Coding standards", 1)[0].strip()
    assert "## Shape of a good task list" in shape and shape in fallback
    assert "Run the whole suite after each task" not in fallback
    assert "This run builds with `maven`" in fallback
    assert "the parts of" in (child.system_prompt or "")
    assert "given here in full" not in (child.system_prompt or "")
    assert "given here in full" not in (whole.system_prompt or "")

    _, node_child, node_ledger = _built(tmp_path / "node", AA_TOOLCHAIN="node")
    node_fallback = _fallback(node_child.system_prompt or "")
    assert "This run builds with `node`" in node_fallback and "`maven`" not in node_fallback
    for word in _OTHER_TOOLCHAIN:
        assert word not in node_fallback, word
    event = next(e for e in read_trace(node_ledger) if e.get("phase") == "child_start")
    assert event["fallback_toolchain"] == "node"

    assert "`node`" in child_fallback_guidelines(NODE)
    nothing = child_fallback_guidelines(None)
    assert "This run builds with" not in nothing and "`maven`" not in nothing
    for dropped in CHILD_FALLBACK_DROPPED_SECTIONS:
        assert dropped in steering_text("developer"), dropped
        assert dropped not in nothing, dropped
    assert "Match the surrounding code" in nothing and "no TODO left behind" in nothing
    # The record a child writes names the file, and the gate accepts it.
    file = ROLE_GUIDANCE["developer"].steering_file
    assert f"Set `fallback_file` to `{file}`" in (child.system_prompt or "")
    record = GuidanceRecord(queries=["q"], fallback_used=True, fallback_file=file, summary="s")
    assert guidance_findings("developer", record) == []


def test_the_whole_run_developer_is_what_it_was(tmp_path: Path) -> None:
    whole, _, _ = _built(tmp_path)
    prompt = whole.system_prompt or ""
    # Its fallback guidelines name the run's toolchain; the rest stands.
    assert prompt.count(_authoring_prompt("developer", toolchain=MAVEN)) == 1
    assert load_prompt("developer").strip().splitlines()[5] in prompt
    assert _authoring_prompt("developer", toolchain=MAVEN).endswith(
        guidance_section("developer", steering=fallback_guidelines("developer", MAVEN))
    )
    # Only a child's run section differs, and only in its Delivery bullet.
    kwargs: dict[str, Any] = {"shell": True, "toolchain": MAVEN}
    run = _developer_run_section(Path("/w"), True, story=None, **kwargs)
    mine = _developer_run_section(Path("/w"), True, story="S-1", **kwargs)
    ours = [line for line in run.splitlines() if "**Delivery.**" in line]
    theirs = [line for line in mine.splitlines() if "**Delivery.**" in line]
    assert len(ours) == len(theirs) == 1 and _WHOLE_RUN[3] in ours[0]
    assert len(theirs[0]) < len(ours[0]) - 400
    # A plan-only run has no Delivery bullet for either.
    assert _developer_run_section(None, False, story="S-1") == _developer_run_section(None, False)
    # Asked for with no fallback text, a role's guidance is the file in full.
    for role in ("business", "architect_design"):
        assert steering_text(role).strip() in guidance_section(role)


def test_every_edit_names_text_the_role_file_holds() -> None:
    role = load_prompt("developer")
    for label, old, new in CHILD_BRIEF_EDITS:
        assert role.count(old) == 1, label
        assert len(new) < len(old), label
    whole = len(_authoring_prompt("developer"))
    # A child's authoring part is over 5,000 characters shorter than the whole-run one.
    for toolchain in (MAVEN, NODE, None):
        assert whole - len(_child_authoring_prompt(toolchain)) > 5_000, toolchain
    with pytest.raises(TypeError):
        factory.child_fallback_guidelines()  # type: ignore[call-arg]
