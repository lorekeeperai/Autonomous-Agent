"""The tests that read dump blocks compare the keys they are about.

The listed sites compare through `named` instead of pinning a whole block of the dump by
equality: a key added to the block fails none of them, a named key that is missing or different
does.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import flow_facts
from tests.unit.dump_keys import MISSING, named

ROOT = Path(__file__).resolve().parents[2]

#: The sites that read a dump block: file -> the whole-block comparisons that must not be in it.
WHOLE_BLOCK_COMPARISONS = {
    "tests/unit/test_aa699_flow_facts_dump_gaps.py": ('trace["segment_findings"] == {',),
    "tests/unit/test_exit_criteria_open_issues_after_aa_657_681.py": (
        'trace["segment_findings"] == {',
        'facts["run"]["harness_log"] == {',
    ),
    "tests/unit/test_flow_facts_multirepo.py": ('x["children"] == {',),
    "tests/unit/test_flow_facts_agentcore_record.py": ("assert surefire == {",),
    "tests/harness/test_flow_facts.py": ('trace["dependencies"] == {',),
    "tests/harness/test_stories_partial_from_landing.py": ("assert landing == [{",),
}


def test_a_key_added_to_a_block_fails_no_comparison_of_named_keys() -> None:
    expected = {"events": 1, "inner": {"stories": 2, "entries": {"not_applicable": "why"}}}
    block = {
        "events": 1,
        "added_later": 7,
        "inner": {"stories": 2, "entries": {"not_applicable": "why"}, "added_too": [1]},
    }
    assert named(block, expected) == expected
    # The dump itself: a key added to a block changes nothing a test names.
    findings = flow_facts._standing_findings([])
    want = {"standing": [], "kinds": {}, "path_claimed_twice": 0}
    assert named(findings, want) == want
    assert named({**findings, "a_key_added_later": 1}, want) == want


def test_a_named_key_that_is_missing_or_different_still_fails() -> None:
    expected = {"events": 1, "inner": {"stories": 2}}
    assert named({"events": 2, "inner": {"stories": 2}}, expected) != expected
    assert named({"events": 1, "inner": {"stories": 3}}, expected) != expected
    assert named({"events": 1}, expected) == {"events": 1, "inner": MISSING}
    assert named({"events": 1, "inner": {}}, expected) == {
        "events": 1,
        "inner": {"stories": MISSING},
    }
    # A list, a number and `None` are compared whole.
    assert named({"rows": [{"a": 1, "b": 2}]}, {"rows": [{"a": 1}]}) == {"rows": [{"a": 1, "b": 2}]}
    assert named(None, expected) is None and named(3, expected) == 3


def test_the_older_tests_compare_through_the_named_keys() -> None:
    for file, comparisons in WHOLE_BLOCK_COMPARISONS.items():
        text = (ROOT / file).read_text(encoding="utf-8")
        assert "named(" in text, file
        for comparison in comparisons:
            assert comparison not in text, f"{file} still pins a whole block: {comparison}"
