"""*Cached space blast radius*, end to end.

An agent that needs a space's blast radius calls Lorekeeper's
`space_blast_radius space_id=<service> format="markdown"`, stores the raw markdown so similar calls are
not repeated, and fetches several spaces concurrently, aggregating the replies.

Groups (1)–(9) re-run the unit tests that pin each criterion, in one place and one order, so a
regression in any of them fails here too; group (10) reads the documents.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.grounding import space_blast_radius as sbr
from autonomous_agent.harness import arm_store_probe
from tests.harness import test_arm_store_probe as probe
from tests.unit import test_context_hook
from tests.unit import test_space_blast_radius as unit

ROOT = Path(__file__).resolve().parents[2]
#: The documents that describe the feature, and what each must say.
DOCUMENTS = ("README.md", "docs/architecture.md", "docs/gotchas.md")
NAMED = (
    "blast_radius_of",  # the tool
    "shared/blast_radius/",  # the page layout
    "concurrent",  # the concurrency
    "lorekeeper_python",  # the image-source derivation
    "tools/list",  # the probe's / smoke's tool list
)


def test_exit_criteria_cached_space_blast_radius(tmp_path: Path) -> None:
    # (1) A second call for a space reads the page and calls Lorekeeper zero times.
    unit.test_a_present_page_is_served_and_lorekeeper_is_not_called(tmp_path / "g1")
    # (2) Two misses are in flight at once; the raw reports are stored verbatim.
    unit.test_misses_are_fetched_concurrently_and_stored_verbatim(tmp_path / "g2")
    # (3) An error for one space leaves the others answered and stores no page.
    unit.test_an_error_for_one_space_is_isolated_and_not_stored(tmp_path / "g3")
    # (4) The aggregate follows the asked order and names the pages; page names are safe.
    unit.test_page_name_sanitises_and_carries_the_direction()
    unit.test_the_aggregate_keeps_the_asked_order_and_names_the_pages(tmp_path / "g4")
    unit.test_empty_ids_and_an_unknown_direction_are_error_text(tmp_path / "g4b")
    unit.test_one_trace_event_per_call(tmp_path / "g4c")
    # (5) Every authoring role, child and researcher holds both names in tools, allowlist and
    #     read_only_tools; preflight refuses a server without space_blast_radius.
    unit.test_the_read_sets_carry_space_blast_radius_and_preflight_requires_it()
    unit.test_the_caller_calls_the_advertised_tool_through_its_client()
    unit.test_every_role_child_and_researcher_holds_the_tool_in_tools_allowlist_and_read_only(
        tmp_path / "g5"
    )
    unit.test_researchers_hold_the_tool_too(tmp_path / "g5b")
    unit.test_no_advertised_tool_builds_no_wrapper(tmp_path / "g5c")
    # (6) BLAST_RADIUS_TOOLS are capped by cap_shared_read.
    unit.test_the_family_is_capped_like_a_shared_read()
    (tmp_path / "g6").mkdir()  # that test mkdirs its run directory without parents
    test_context_hook.test_a_blast_radius_result_is_capped_like_a_shared_read(tmp_path / "g6")
    # (7) The prompt files open their blast-radius / route step with blast_radius_of.
    unit.test_the_prompts_open_the_blast_radius_step_with_the_tool()
    # (8) build.sh derives the source from autonomous_agent.toml, refuses an invalid one, and its
    #     required_tools equals LOREKEEPER_READ_TOOLS.
    unit.test_build_sh_derives_the_source_from_the_toml_and_refuses_an_invalid_one(tmp_path / "g8")
    unit.test_build_sh_required_tools_equal_the_product_set_and_the_smoke_lists_tools()
    # (9) The store probe parses tools/list and refuses a missing name.
    probe.test_the_probe_sends_three_messages_and_parses_the_tool_names()
    probe.test_a_missing_read_tool_is_a_refusal_naming_build_sh()
    # (10) The documents name the feature's parts; the module docstrings name the tool.
    test_the_documents_carry_the_dated_bracket()


def test_the_documents_carry_the_dated_bracket() -> None:
    for name in DOCUMENTS:
        text = (ROOT / name).read_text()
        for needle in NAMED:
            assert needle in text, f"{name}: does not name {needle!r}"
    assert sbr.__doc__ and "blast_radius_of" in sbr.__doc__
    assert arm_store_probe.__doc__ and "tools/list" in arm_store_probe.__doc__
