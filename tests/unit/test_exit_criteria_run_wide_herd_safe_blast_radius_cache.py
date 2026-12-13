"""Run-wide herd-safe blast-radius cache, end to end.

(1) a researcher mounts
`/agent` and `/shared`, not `/workspace`, and its tools carry no shared tool; (2) `local_ledger` reports
`mounted`/`private` and the event carries `cache`; (3) two concurrent instances over one directory make
one fetch and the other reports `cached` + `waited`; (4) a stale marker is taken over, a failed fetch
clears the marker, a timed-out wait falls back to fetching; (5) the researcher prompts and the documents
carry the dated bracket.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.grounding import space_blast_radius as sbr
from tests.unit import test_agent_main, test_dispatcher
from tests.unit import test_space_blast_radius as unit

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = ("README.md", "docs/architecture.md", "docs/gotchas.md")
NAMED = ("blast_radius_of", ".fetching", "researcher")
#: What the README names of the cache: the tool and who shares it, not the marker file.
README_NAMED = ("blast_radius_of", "researcher")


def test_exit_criteria_run_wide_herd_safe_blast_radius_cache(tmp_path: Path) -> None:
    # (1) the researcher container binds /agent and /shared, never /workspace; no shared tools.
    test_dispatcher.test_a_contained_agent_result_satisfies_the_existing_readers(tmp_path / "g1")
    unit.test_researchers_hold_no_shared_tools_even_with_a_shared_ledger(tmp_path / "g1b")
    # (2) the cache scope: ledger and event.
    test_agent_main.test_local_ledger_records_the_shared_scope(tmp_path / "g2")
    test_agent_main.test_container_mounts_are_recognised_by_mount_point_not_by_presence(
        tmp_path / "g2b"
    )
    unit.test_the_event_carries_the_cache_scope_and_the_unstored_pages(tmp_path / "g2c")
    # (3) one fetch for two concurrent misses; the peer waits and serves the page as cached.
    unit.test_two_concurrent_misses_over_one_directory_fetch_once(tmp_path / "g3")
    # (4) stale marker, failed fetch, timed-out wait.
    unit.test_a_stale_marker_is_taken_over(tmp_path / "g4a")
    unit.test_a_failed_fetch_clears_the_marker_and_stores_no_page(tmp_path / "g4b")
    unit.test_a_timed_out_wait_falls_back_to_fetching(tmp_path / "g4c")
    unit.test_marker_constants_and_path()
    # (5) the prompts and the documents.
    unit.test_the_prompts_open_the_blast_radius_step_with_the_tool()
    test_the_documents_name_the_cache()


def test_the_documents_name_the_cache() -> None:
    for name in DOCUMENTS:
        text = (ROOT / name).read_text(encoding="utf-8")
        for needle in README_NAMED if name == "README.md" else NAMED:
            assert needle in text, f"{name}: does not name {needle!r}"
    module = Path(sbr.__file__).read_text(encoding="utf-8")
    assert sbr.MARKER_SUFFIX in module and "herd" in module.lower()
