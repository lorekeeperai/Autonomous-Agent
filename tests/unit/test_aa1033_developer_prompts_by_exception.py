"""The Developer's prompts report by exception.

A story's Developer writes a short overview of what the story did not carry, one test figure per
repository and leaves alone a failing test it did not cause; the test preflight reports the
overrides a build needed; the integration pass tests one shared convention across its boundary
and does not repeat a suite a story already ran. None of the files grew.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent import project_config
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.nodes import render
from autonomous_agent.nodes import test_preflight as preflight
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt
from autonomous_agent.toolchain import MAVEN, NODE

PROMPTS = Path(project_config.PACKAGE_DIR) / "grounding" / "prompts"
#: The sizes the files had before the rules below were written, in characters.
DEVELOPER_PROMPT_CHARS = 12_039
IMPLEMENTATION_STEERING_CHARS = 1_835
PREFLIGHT_CHARS = {"developer_test_preflight.md": 683, "developer_test_preflight_node.md": 1_189}
PREFLIGHT_GROWTH = 600
#: The cap of the assembled integration brief, in words.
INTEGRATION_WORDS = 640
#: The properties the gate sets itself and takes from no recipe.
GATE_OWNED = ("maven.repo.local", "skipTests", "maven.test.skip")


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _developer() -> str:
    return _collapsed(load_prompt("developer"))


def _child() -> str:
    """The role file as a story's Developer is handed it."""
    text = load_prompt("developer")
    for heading in factory.CHILD_DROPPED_SECTIONS:
        text = factory._without_section(text, heading)
    return _collapsed(text)


def _preflights() -> dict[str, str]:
    return {t.name: _collapsed(preflight.preflight_prompt(t)) for t in (MAVEN, NODE)}


def _integration_briefs() -> list[str]:
    return [
        factory.integration_brief(toolchain=toolchain, multirepo=multirepo)
        for toolchain in (MAVEN, NODE)
        for multirepo in (False, True)
    ]


def test_the_overview_is_at_most_120_words_by_exception() -> None:
    child = _child()
    assert "by exception and in at most 120 words" in child
    assert (
        "the decisions the story did not carry, what you did not verify, and what a peer must know"
        in child
    )
    assert "Do not restate the story or list the conventions you followed" in child
    assert "400 words" not in child
    assert "at most 120 words" in _collapsed(factory.child_fallback_guidelines(MAVEN))


def test_the_blast_radius_summary_is_two_sentences_or_additive() -> None:
    child = _child()
    assert "`summary` is two sentences, or `additive: no existing component changed`" in child
    fallback = _collapsed(factory.child_fallback_guidelines(None))
    assert "`additive: no existing component changed`" in fallback


def test_verification_reports_the_last_whole_suite_run_of_each_repository() -> None:
    child = _child()
    assert (
        "**`verification`** — the last whole-suite run of each repository you touched: tests "
        "run, failed, the failing names" in child
    )
    assert "never a sum of runs" in child
    assert "`module_scope` says `selection` when you ran only a selection" in child
    # The word the merged plan reads a selection by.
    assert render.is_selection(["orders (selection)"]) and "`orders (selection)`" in child


def test_a_failing_test_the_story_did_not_cause_is_left_alone() -> None:
    wanted = (
        "A failing test your change did not cause is listed and left alone, unless your story's "
        "done condition runs its class"
    )
    assert wanted in _child()
    # The whole-run Developer's own section keeps its rule.
    assert "directly covers a file" in _developer() and "policy violation" in _developer()


def test_the_build_recipe_block_is_the_command_to_use() -> None:
    child = _child()
    assert f"The `{preflight.RECIPE_BLOCK_HEADING}` block" in child
    assert "when present, is the command to use" in child


def test_the_preflight_reports_the_smallest_overrides_as_recipes() -> None:
    for name, prompt in _preflights().items():
        assert "find the smallest command-line overrides that make it run" in prompt, name
        assert "report them in `recipes`" in prompt, name
        for field in ("`repository`", "`command`", "`properties`", "`observed`"):
            assert field in prompt, (name, field)
        assert "`.` or `scratch/<repo>`" in prompt, name
        assert "what failed without them" in prompt, name
    assert "does not compile or start" in _preflights()[MAVEN.name]
    assert {"repository", "command", "properties", "observed"} <= set(
        preflight.BuildRecipe.model_fields
    )


def test_the_preflight_reports_nothing_the_gate_sets_itself() -> None:
    maven = _preflights()[MAVEN.name]
    for name in GATE_OWNED:
        assert f"`{name}`" in maven, name
    assert "or a local repository path" in maven
    sentence = maven.split("report them in `recipes`", 1)[1].split(". ", 1)[0]
    assert "never" in sentence and all(name in sentence for name in GATE_OWNED)


def test_the_preflight_never_states_a_cause_it_did_not_reproduce() -> None:
    for name, prompt in _preflights().items():
        assert "state a cause you did not reproduce" in prompt, name
        assert "never" in prompt.split("state a cause you did not reproduce", 1)[0][-80:], name


def test_the_integration_pass_runs_one_cross_boundary_test() -> None:
    for brief in _integration_briefs():
        assert (
            "When two repositories gained a shared convention (a route one calls, the "
            "other serves), write or run one test driving the real producer against the real "
            "consumer, or say in `status_markdown` why not." in brief
        )


def test_the_integration_pass_does_not_repeat_a_suite_a_story_ran() -> None:
    for brief in _integration_briefs():
        assert (
            "Do not re-run a whole suite a story last ran on this commit with nothing changed "
            "since: run what changed and the cross-boundary test." in brief
        )


def test_no_file_grew_and_the_integration_brief_keeps_its_cap() -> None:
    assert len(load_prompt("developer")) <= DEVELOPER_PROMPT_CHARS
    assert len(steering_text("developer")) <= IMPLEMENTATION_STEERING_CHARS
    for name, before in PREFLIGHT_CHARS.items():
        grown = len((PROMPTS / name).read_text(encoding="utf-8")) - before
        assert grown <= PREFLIGHT_GROWTH, (name, grown)
    for brief in _integration_briefs():
        assert len(brief.split()) < INTEGRATION_WORDS, len(brief.split())
