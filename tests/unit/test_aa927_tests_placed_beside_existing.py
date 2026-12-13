"""A child whose write scope holds failing test classes is told where its story's tests go.

The block a child receives lists the failing tests under its write scope; it carries one sentence
on placement - beside the existing test class - that yields to a class the story names.
"""

from typing import Any

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.dev_pool import (
    TEST_PLACEMENT_RULE,
    child_baseline_block,
    child_first_message,
)
from autonomous_agent.nodes.test_preflight import (
    DEVELOPER_RULE,
    Baseline,
    baseline_block,
)


def _baseline() -> Baseline:
    failed = [
        *(f"alpha.service.AlphaServiceImplTest#case{n}" for n in range(3)),
        *(f"beta.controller.BetaControllerTest#case{n}" for n in range(40)),
    ]
    return Baseline(failed=failed, errors={}, tests_total=300, source="surefire")


def test_the_sentence_says_where_tests_go_and_yields_to_the_story() -> None:
    rule = TEST_PLACEMENT_RULE
    assert "already has a test class" in rule and "go in that class" in rule
    assert "your story names" in rule, "a class the design names for the tests stands"
    assert "new class you add" in rule, "new code still gets its own test class"
    assert "listed above" in rule, "the failing classes the child would meet are the block's own"
    assert len(rule) < 500


def test_a_child_with_failing_classes_in_scope_reads_it_before_the_repair_rule() -> None:
    block, counts = child_baseline_block(_baseline(), ["svc-alpha/src/main/java/alpha/"])
    text = block["text"]
    assert text.count(TEST_PLACEMENT_RULE) == 1
    last_entry = text.rindex("AlphaServiceImplTest#case2")
    assert last_entry < text.index(TEST_PLACEMENT_RULE) < text.index(DEVELOPER_RULE)
    assert counts == {"baseline_failed": 43, "baseline_handed": 3, "baseline_withheld": 40}


def test_a_child_with_none_in_scope_and_the_other_readers_do_not_get_it() -> None:
    baseline = _baseline()
    block, _ = child_baseline_block(baseline, ["svc-delta/src/main/java/delta/"])
    assert "go in that class" not in block["text"]
    assert "go in that class" not in baseline_block(baseline)["text"]
    assert "go in that class" not in baseline_block(baseline, audience="integration")["text"]


def test_the_first_message_of_a_child_carries_it_once(tmp_path: Any) -> None:
    baseline = _baseline()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run_dir)}
    blocks = [{"text": "Implement the story."}, baseline_block(baseline)]
    task = child_first_message(
        blocks,
        None,
        "NOTE",
        story="S-1",
        baseline=baseline,
        writes_under=["svc-alpha/src/main/java/alpha/service/AlphaServiceImpl.java"],
        ledger=ledger,  # type: ignore[arg-type]
    )
    text = "\n".join(str(block.get("text") or "") for block in task)
    assert text.count(TEST_PLACEMENT_RULE) == 1
    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]  # type: ignore[arg-type]
    assert events and events[-1]["baseline_handed"] == 3
