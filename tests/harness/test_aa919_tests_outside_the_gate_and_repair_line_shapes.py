"""Tests an arm adds outside what the gate ran are named on its row, and every repair line shape
on the record is read or listed.

Tests added in a directory that is no module of the build - static pages beside the services - are
never reached by the gate's test command. The `REPAIRED_TEST:` shapes covered: a remark in brackets
after the file, ids joined by a slash or by "and", a part written before the id, and lines with no
`related to`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts, outside_gate, test_repairs
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.scoring import Score

MARK = test_repairs.REPAIRED_MARK


def _patch(files: dict[str, list[str]]) -> str:
    out: list[str] = []
    for path, added in files.items():
        out += [
            f"diff --git a/{path} b/{path}",
            "new file mode 100644",
            "--- /dev/null",
            f"+++ b/{path}",
            f"@@ -0,0 +1,{len(added)} @@",
            *(f"+{line}" for line in added),
        ]
    return "\n".join(out) + "\n"


def _gate(**rows: dict[str, Any]) -> dict[str, Any]:
    return {"ran": True, "by_service": rows}


RAN = {"built": "success", "compiled": True, "tests": 3, "failures": 0}
JS_TESTS = ["test('adds', function () {", "  expect(1).toBe(1)", "})", "it('removes', () => {})"]
JAVA_TESTS = ["    @Test", "    public void one() {}", "    @Test", "    public void two() {}"]

# --- (a) the tests no gate ran ------------------------------------------------------------------


def test_tests_added_under_no_row_of_the_gate_are_counted_by_directory() -> None:
    diff = _patch(
        {
            "pages-part/static/js/list.test.js": JS_TESTS,
            "pages-part/static/js/move.test.js": JS_TESTS[:3],
            "pages-part/static/js/move.js": ["function move() {}"],
            "svc-one/src/test/java/a/OneTest.java": JAVA_TESTS,
            "svc-two/src/test/java/b/TwoTest.java": JAVA_TESTS,
        }
    )
    found = outside_gate.tests_outside_gate(diff, _gate(**{"svc-one": RAN}))

    # svc-one ran; svc-two and the pages directory have no row: their tests are in no total.
    assert found == {
        "count": 5,
        "files": 3,
        "by_directory": {"pages-part": 3, "svc-two": 2},
    }


def test_a_row_that_was_not_built_ran_nothing_and_a_gate_that_did_not_run_says_nothing() -> None:
    diff = _patch({"svc-two/src/test/java/b/TwoTest.java": JAVA_TESTS})
    skipped = {"built": "skipped", "compiled": False, "tests": 0, "failures": 0}

    assert outside_gate.tests_outside_gate(diff, _gate(**{"svc-two": skipped})) == {
        "count": 2,
        "files": 1,
        "by_directory": {"svc-two": 2},
    }
    assert outside_gate.tests_outside_gate(diff, _gate(**{"svc-two": RAN})) is None
    # A many-part row is a repository; a package the arm added has the row `<repo>/<package>`.
    nested = _patch({"repo-one/packages/new/test/a.test.js": JS_TESTS})
    assert outside_gate.tests_outside_gate(nested, _gate(**{"repo-one/packages/new": RAN})) is None
    assert outside_gate.tests_outside_gate(diff, {"ran": False, "by_service": {}}) is None
    assert outside_gate.tests_outside_gate(diff, None) is None
    assert outside_gate.tests_outside_gate("", _gate(**{"svc-one": RAN})) is None


def test_a_deleted_test_file_and_a_file_that_is_no_test_are_not_counted() -> None:
    deleted = (
        "diff --git a/pages-part/a.test.js b/pages-part/a.test.js\n"
        "deleted file mode 100644\n--- a/pages-part/a.test.js\n+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n-test('x', () => {})\n"
    )
    assert outside_gate.tests_outside_gate(deleted, _gate(**{"svc-one": RAN})) is None
    plain = _patch({"pages-part/readme.md": ["test('not a test file', () => {})"]})
    assert outside_gate.tests_outside_gate(plain, _gate(**{"svc-one": RAN})) is None


def test_the_directories_are_bounded_and_the_count_stays_whole() -> None:
    files = {f"part-{n:02d}/test/a.test.js": JS_TESTS[:3] for n in range(25)}
    found = outside_gate.tests_outside_gate(_patch(files), _gate(**{"svc-one": RAN}))

    assert found is not None
    assert found["count"] == 25 and found["files"] == 25
    assert len(found["by_directory"]) == outside_gate.DIRECTORIES_CAP
    assert found["directories_omitted"] == 25 - outside_gate.DIRECTORIES_CAP


def test_the_row_gains_the_key_only_when_there_is_one_and_nothing_else_moves() -> None:
    diff = _patch({"pages-part/static/js/list.test.js": JS_TESTS})
    trial = Trial(task_id="t", arm="x", trial=1, status="ok")
    trial.score = Score(gate_ran=True, compiled=True, gate_summary="3 tests; 0 failing")
    trial.score.detail["gate"] = _gate(**{"svc-one": RAN})
    before = json.loads(json.dumps(trial.as_dict()))

    outside_gate.record(trial, diff)

    after = json.loads(json.dumps(trial.as_dict()))
    assert after["score"]["detail"]["gate"].pop(outside_gate.TESTS_OUTSIDE_GATE_KEY) == {
        "count": 2,
        "files": 1,
        "by_directory": {"pages-part": 2},
    }
    assert after == before, "recorded only: no status, verdict, total or summary changes"

    clean = Trial(task_id="t", arm="a", trial=1, status="ok")
    clean.score.detail["gate"] = _gate(**{"svc-one": RAN})
    outside_gate.record(clean, _patch({"svc-one/src/test/java/a/OneTest.java": JAVA_TESTS}))
    assert outside_gate.TESTS_OUTSIDE_GATE_KEY not in clean.score.detail["gate"]
    # No gate on the row (skipped, or it could not run): nothing is written and nothing raises.
    bare = Trial(task_id="t", arm="b", trial=1, status="ok")
    outside_gate.record(bare, diff)
    assert "gate" not in bare.score.detail


def test_the_report_says_it_in_one_line_under_the_per_arm_table() -> None:
    held = {"count": 26, "files": 2, "by_directory": {"pages-part": 26}}
    lines = outside_gate.report_lines(
        [("arm A", {"ran": True}), ("arm X", {"ran": True, "tests_outside_gate": held})]
    )

    said = (
        "> **Tests outside the gate.** arm X: 26 tests in 2 files under `pages-part` - added or "
        "changed by the arm in a directory the gate did not run, so they are in no total and no "
        "verdict."
    )
    assert lines == [said, ""]
    assert outside_gate.report_lines([("arm A", {"ran": True}), ("arm B", None)]) == []


def test_both_gates_record_it_the_report_prints_it_and_the_dump_carries_it() -> None:
    harness = Path(outside_gate.__file__).with_name("abx_harness.py").read_text(encoding="utf-8")
    assert harness.count("outside_gate.record(") == 2, "the mono and the multirepo trial body"
    report = Path(outside_gate.__file__).with_name("arm_run.py").read_text(encoding="utf-8")
    assert "outside_gate.report_lines(" in report

    held = {"count": 2, "files": 1, "by_directory": {"pages-part": 2}}
    dumped = flow_facts._gate_facts({"ran": True, "by_service": {}, "tests_outside_gate": held})
    assert dumped is not None and dumped["tests_outside_gate"] == held
    bare = flow_facts._gate_facts({"ran": True, "by_service": {}})
    assert bare is not None and bare["tests_outside_gate"] is None


# --- (b) the repair line shapes ------------------------------------------------------------------


def _stream(*lines: str) -> list[str]:
    message = {"role": "assistant", "content": [{"type": "text", "text": "\n".join(lines)}]}
    return [json.dumps({"type": "assistant", "message": message})]


def _declared(*lines: str) -> list[tuple[str, str, tuple[str, ...]]]:
    return [
        (found["test"], found["related_file"], tuple(found["annotations"]))
        for found in test_repairs.annotated_repairs_of_stream(_stream(*lines))
    ]


def test_a_remark_in_brackets_after_the_file_is_skipped() -> None:
    line = f"{MARK} OneTest#testUpdate1 — related to One.java (update now keeps the stamp): NPE"

    assert _declared(line) == [("OneTest#testUpdate1", "One.java", ())]
    assert test_repairs.repaired_lines_unread_of_stream(_stream(line)) == []
    method = f"{MARK} OneTest#testUpdate1 — related to One.update (now keeps the stamp): stub"
    assert _declared(method) == [("OneTest#testUpdate1", "One.update", ())]


def test_ids_joined_by_a_slash_or_by_and_are_each_a_declaration() -> None:
    slash = f"{MARK} OneTest#testRun1 / #testRun2 — related to One.java: stale ports."
    assert _declared(slash) == [
        ("OneTest#testRun1", "One.java", ()),
        ("OneTest#testRun2", "One.java", ()),
    ]
    joined = f"{MARK} OneTest#testRun and TwoTest#testRun — related to One.java: the stub chain"
    assert _declared(joined) == [
        ("OneTest#testRun", "One.java", ()),
        ("TwoTest#testRun", "One.java", ()),
    ]
    assert test_repairs.repaired_lines_unread_of_stream(_stream(slash, joined)) == []


def test_as_many_files_as_ids_are_read_in_order_and_any_other_number_stays_unread() -> None:
    paired = f"{MARK} OneTest#testRun and TwoTest#testRun — related to One.java / Two.java: stub"
    assert _declared(paired) == [
        ("OneTest#testRun", "One.java", ()),
        ("TwoTest#testRun", "Two.java", ()),
    ]
    assert test_repairs.repaired_lines_unread_of_stream(_stream(paired)) == []
    # Three ids against two files: which file an id belongs to is a guess - not read.
    uneven = f"{MARK} A#m1 / #m2 / #m3 — related to One.java / Two.java: stub"
    assert _declared(uneven) == []
    assert test_repairs.repaired_lines_unread_of_stream(_stream(uneven)) == [
        "A#m1 / #m2 / #m3 — related to One.java / Two.java: stub"
    ]


def test_a_part_written_before_the_id_is_its_annotation() -> None:
    line = f"{MARK} part-a OneTest#testDelete — related to part-a One.java: matcher NPE"

    assert _declared(line) == [("OneTest#testDelete", "One.java", ("part-a", "part-a"))]
    assert test_repairs.repaired_lines_unread_of_stream(_stream(line)) == []
    # ... and resolves the short id inside the row it names, as `(part-a)` after the id does.
    rows = {"part-a": {"newly_passing": ["a.b.OneTest#testDelete"]}, "part-b": {}}
    declared, resolved = test_repairs._resolve_in_modules(
        test_repairs.annotated_repairs_of_stream(_stream(line)), rows
    )
    assert [d["test"] for d in declared] == ["a.b.OneTest#testDelete"]
    assert resolved == [
        {"declared": "OneTest#testDelete", "module": "part-a", "test": "a.b.OneTest#testDelete"}
    ]


def test_what_is_still_no_declaration_stays_listed() -> None:
    no_related = f"{MARK} OneTest#testFind — exercises the changed behaviour: matcher NPE"
    two_words = f"{MARK} now fixed OneTest#testFind — related to One.java: x"

    # Prose after the file and a comma is read (its own test).
    lines = _stream(no_related, two_words)
    assert _declared(no_related, two_words) == []
    assert test_repairs.repaired_lines_unread_of_stream(lines) == [
        "OneTest#testFind — exercises the changed behaviour: matcher NPE",
        "now fixed OneTest#testFind — related to One.java: x",
    ]
    assert test_repairs.repaired_lines_of_stream(lines) == 2


def test_a_line_an_earlier_pattern_reads_is_read_as_before() -> None:
    lines = [
        f"{MARK} a.b.OneTest#m1, #m2 (part-a) — related to src/One.java: reason / with a slash",
        f"{MARK} repo-one::suite and more::adds a / b — related to src/one.js: node title",
        f"{MARK} T#m (part-a), T#m (part-b) — related to the same file",
    ]
    assert _declared(*lines) == [
        ("a.b.OneTest#m1", "src/One.java", ("part-a",)),
        ("a.b.OneTest#m2", "src/One.java", ("part-a",)),
        ("repo-one::suite and more::adds a / b", "src/one.js", ()),
        ("T#m", "src/one.js", ("part-a",)),
        ("T#m", "src/one.js", ("part-b",)),
    ]
