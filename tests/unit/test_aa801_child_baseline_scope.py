"""A child is handed the pre-existing failing tests under its own write scope, and the page.

On an estate with many pre-existing failures the whole preflight block is large, and the same
block names the page holding the list. A child gets the entries its story's `writes_under` claims
plus the page's path; a child with none gets the count and the path only; the counts handed and
withheld are on the trace.
"""

from typing import Any

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.dev_pool import (
    child_baseline_block,
    child_first_message,
    failing_under,
)
from autonomous_agent.nodes.test_preflight import (
    BASELINE_PAGE,
    Baseline,
    baseline_block,
)


def _baseline() -> Baseline:
    failed = [
        *(f"alpha.service.AlphaServiceImplTest#case{n}" for n in range(3)),
        *(f"beta.controller.BetaControllerTest#case{n}" for n in range(120)),
        "test/unit/gamma.test.js#rejects an empty body",
    ]
    return Baseline(
        failed=failed,
        errors={failed[0]: "AssertionError: expected 200 but was 405"},
        tests_total=900,
        source="surefire",
    )


def test_entries_under_the_write_scope_are_found() -> None:
    failed = _baseline().failed
    # A directory of a source root: the class's package starts where the entry ends.
    assert failing_under(failed, ["svc-alpha/src/test/java/alpha/"]) == failed[:3]
    assert failing_under(failed, ["svc-alpha/src/main/java/alpha/service/"]) == failed[:3]
    # A file: the test's own file, or the class its name says it covers.
    assert (
        failing_under(failed, ["svc-alpha/src/main/java/alpha/service/AlphaServiceImpl.java"])
        == failed[:3]
    )
    # A test id that is a file path, against a directory and a file entry.
    assert failing_under(failed, ["svc-gamma/test/unit/"]) == [failed[-1]]
    assert failing_under(failed, ["svc-gamma/test/unit/gamma.test.js"]) == [failed[-1]]
    assert failing_under(failed, ["svc-delta/src/main/java/delta/"]) == []
    assert failing_under(failed, []) == []


def test_a_child_with_entries_gets_them_and_the_path() -> None:
    baseline = _baseline()
    whole = baseline_block(baseline)["text"]
    block, counts = child_baseline_block(baseline, ["svc-alpha/src/main/java/alpha/"])
    text = block["text"]
    assert text.startswith("## Pre-existing failing tests (preflight)")
    assert counts == {"baseline_failed": 124, "baseline_handed": 3, "baseline_withheld": 121}
    for test in baseline.failed[:3]:
        assert f"`{test}`" in text
    assert "AssertionError: expected 200 but was 405" in text
    assert "beta.controller" not in text and "gamma.test.js" not in text
    assert "PREFLIGHT_FAILED_TESTS: 124 —" in text and "3 under" in text
    assert f"`shared_read` (path `{BASELINE_PAGE}`)" in text
    assert "implementation.repaired_tests" in text, "the repair rule rides with the entries"
    assert len(text) < len(whole) / 3


def test_a_child_with_no_entries_gets_the_path_only() -> None:
    baseline = _baseline()
    block, counts = child_baseline_block(baseline, ["svc-delta/src/main/java/delta/"])
    text = block["text"]
    assert counts == {"baseline_failed": 124, "baseline_handed": 0, "baseline_withheld": 124}
    assert "PREFLIGHT_FAILED_TESTS: 124 —" in text and "none under" in text
    assert f"`shared_read` (path `{BASELINE_PAGE}`)" in text
    assert "#case" not in text and "\n- " not in text
    assert len(text) < 700


def test_the_first_message_swaps_the_block_and_records_the_counts(tmp_path: Any) -> None:
    baseline = _baseline()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run_dir)}
    blocks = [{"text": "Original Task: do it"}, {"text": "hand-off"}, baseline_block(baseline)]
    task = child_first_message(
        blocks,
        None,
        "NOTE",
        story="S-2",
        baseline=baseline,
        writes_under=["svc-alpha/src/test/java/alpha/"],
        ledger=ledger,  # type: ignore[arg-type]
    )
    assert [b["text"] for b in task[:2]] == ["Original Task: do it", "hand-off"]
    assert task[2] == child_baseline_block(baseline, ["svc-alpha/src/test/java/alpha/"])[0]
    assert task[3] == {"text": "NOTE"}
    assert blocks[2] == baseline_block(baseline), "the node's own blocks are not edited"
    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]  # type: ignore[arg-type]
    assert len(events) == 1
    event = events[0]
    assert event["node"] == "developer" and event["role"] == "developer[S-2]"
    assert (event["baseline_failed"], event["baseline_handed"], event["baseline_withheld"]) == (
        124,
        3,
        121,
    )
    assert event["chars"] == sum(len(b["text"]) for b in task)

    # No baseline on the run: the blocks unchanged, plus the note.
    plain = child_first_message(
        blocks[:2], None, "NOTE", story="S-2", baseline=None, writes_under=[], ledger=None
    )
    assert plain == [*blocks[:2], {"text": "NOTE"}]


def test_a_module_that_did_not_compile_is_named_to_the_story_that_writes_in_it() -> None:
    baseline = Baseline(
        failed=[], source="surefire", modules_not_compiling=["svc-alpha", "svc-beta"]
    )
    text = child_baseline_block(baseline, ["svc-alpha/src/main/java/alpha/"])[0]["text"]
    assert "`svc-alpha`" in text and "svc-beta" not in text
    assert "svc-alpha" not in child_baseline_block(baseline, ["svc-delta/src/"])[0]["text"]
