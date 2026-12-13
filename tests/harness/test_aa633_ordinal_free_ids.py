"""A test id never carries the runner's running assertion number.

A TAP-to-xunit report names every case ``#N title``. With the number in the id, one added test
would renumber every later id and a regression would be compared by position, not by test. The id
is the suite and the title, with the occurrence index within the same title (``title @2``) keeping
two assertions of one name apart; TAP read from stdout counts its repeated titles the same way.

Pure parsing, no gate run.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness.node_gate import _compare, parse_junit, parse_tap

SUITE = "test/unit/ledger.test.js"


def xunit(path: Path, cases: list[tuple[str, bool]]) -> Path:
    """A TAP-to-xunit report: ``#N <title>`` per case, in order; ``False`` = a failure child."""
    body = "".join(
        (
            f'<testcase name="#{n} {title}"/>'
            if ok
            else f'<testcase name="#{n} {title}"><failure>no</failure></testcase>'
        )
        for n, (title, ok) in enumerate(cases, 1)
    )
    path.write_text(
        f'<?xml version="1.0"?><testsuites><testsuite name="{SUITE}">{body}</testsuite></testsuites>',
        encoding="utf-8",
    )
    return path


def ids(repo: str, parsed: dict[str, str]) -> dict[str, str]:
    return {f"{repo}::{key}": outcome for key, outcome in parsed.items()}


HUNDRED = [(f"rule {k} holds", True) for k in range(1, 101)]


def test_the_ordinal_is_not_part_of_the_id(tmp_path: Path) -> None:
    parsed = parse_junit([xunit(tmp_path / "xunit.xml", [("posts the entry", True)])])
    assert parsed == {f"{SUITE}::posts the entry": "pass"}


def test_one_test_inserted_before_100_others_changes_no_id(tmp_path: Path) -> None:
    baseline = ids("svc", parse_junit([xunit(tmp_path / "base.xml", HUNDRED)]))
    grown = [("a new rule holds", True), *HUNDRED]
    current = ids("svc", parse_junit([xunit(tmp_path / "arm.xml", grown)]))
    assert len(baseline) == 100 and len(current) == 101
    row = _compare("svc", current, baseline)
    assert "vanished" not in row
    assert row["regressions"] == []


def test_a_real_failure_after_the_inserted_test_is_one_regression(tmp_path: Path) -> None:
    baseline = ids("svc", parse_junit([xunit(tmp_path / "base.xml", HUNDRED)]))
    broken = [("a new rule holds", True), *HUNDRED]
    broken[41] = (broken[41][0], False)
    current = ids("svc", parse_junit([xunit(tmp_path / "arm.xml", broken)]))
    row = _compare("svc", current, baseline)
    assert row["regressions"] == [f"svc::{SUITE}::rule 41 holds"]
    assert "vanished" not in row


def test_a_failing_inserted_test_fakes_no_regression(tmp_path: Path) -> None:
    baseline = ids("svc", parse_junit([xunit(tmp_path / "base.xml", HUNDRED)]))
    current = ids(
        "svc", parse_junit([xunit(tmp_path / "arm.xml", [("a new rule holds", False), *HUNDRED])])
    )
    assert _compare("svc", current, baseline)["regressions"] == []


def test_repeated_titles_are_kept_apart_by_their_occurrence(tmp_path: Path) -> None:
    cases = [("should be truthy", True), ("should be equal", True), ("should be truthy", False)]
    parsed = parse_junit([xunit(tmp_path / "xunit.xml", cases)])
    assert parsed == {
        f"{SUITE}::should be truthy": "pass",
        f"{SUITE}::should be equal": "pass",
        f"{SUITE}::should be truthy @2": "fail",
    }


def test_a_title_that_only_starts_with_a_number_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuite name="sums"><testcase classname="sums" name="2 plus 2 is 4"/>'
        '<testcase classname="sums" name="2 plus 2 is 4"/></testsuite>',
        encoding="utf-8",
    )
    assert parse_junit([path]) == {"sums::2 plus 2 is 4": "pass"}, "no ordinal, no occurrence index"


def test_stdout_tap_counts_repeated_titles_by_occurrence() -> None:
    text = (
        "TAP version 13\n# posts\nok 1 should be truthy\nnot ok 2 should be truthy\n"
        "ok 3 should be equal\n1..3\n"
    )
    assert parse_tap(text) == {
        "tap::posts > should be truthy": "pass",
        "tap::posts > should be truthy @2": "fail",
        "tap::posts > should be equal": "pass",
    }


def test_stdout_tap_ids_do_not_move_when_an_assertion_is_inserted() -> None:
    before = "# a\nok 1 one\nok 2 two\n# b\nok 3 one\n"
    after = "# new\nok 1 zero\n# a\nok 2 one\nok 3 two\n# b\nok 4 one\n"
    assert set(parse_tap(before)) <= set(parse_tap(after))
