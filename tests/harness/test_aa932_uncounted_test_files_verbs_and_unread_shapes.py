"""Tests outside the gate are counted in the styles no declaration pattern reads, a file that
still cannot be counted is said, a verb before a repair id is no part, and two more repair line
shapes are read or named.

The styles: home-made runners (`check('name', function () {`), a table of named functions, a page
with its tests inline, a test file of an infrastructure language, scripts of bare assertions, and
helper or data files.
"""

from __future__ import annotations

import json
from typing import Any

from autonomous_agent.harness import outside_gate, test_repairs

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


GATE: dict[str, Any] = {"ran": True, "by_service": {"svc-one": {"built": "success", "tests": 1}}}


def _found(files: dict[str, list[str]]) -> dict[str, Any]:
    found = outside_gate.tests_outside_gate(_patch(files), GATE)
    assert found is not None
    return found


def _stream(*lines: str) -> list[str]:
    message = {"content": [{"type": "text", "text": "\n".join(lines)}]}
    return [json.dumps({"type": "assistant", "message": message})]


def _declared(*lines: str) -> list[tuple[str, str, tuple[str, ...]]]:
    return [
        (found["test"], found["related_file"], tuple(found["annotations"]))
        for found in test_repairs.annotated_repairs_of_stream(_stream(*lines))
    ]


# --- (a) the styles no pattern read --------------------------------------------------------------


def test_a_home_made_runner_and_a_table_of_named_functions_are_counted() -> None:
    runner = [
        "function check(name, fn) {",
        "  try { fn(); } catch (e) { failed += 1; }",
        "}",
        "check('adds a row', function () {",
        "});",
        'check("removes a row", () => {',
        "});",
        "check(`moves a row`, async function () {",
        "});",
    ]
    table = [
        "var tests = {",
        "    'shows a delay': function (t) {",
        "    },",
        '    "shows nothing": async (t) => {',
        "    },",
        "};",
        "Object.keys(tests).forEach(function (name) {",
        "});",
    ]
    found = _found({"pages/test/list_test.js": runner, "pages/test/label.test.js": table})

    assert found == {"count": 5, "files": 2, "by_directory": {"pages": 5}}


def test_a_file_a_framework_pattern_reads_is_counted_as_before() -> None:
    # The grouping call, a hook with a title and an object in a framework file add nothing.
    framework = [
        "describe('the list', function () {",
        "  beforeEach('reset', function () {});",
        "  const stubs = { 'get': function () {} };",
        "  it('adds', function () {});",
        "  test.each([[1], [2]])('adds %i', (n) => {});",
        "});",
    ]
    assert _found({"pages/test/list.test.js": framework})["count"] == 2
    grouped = ["describe('the list', function () {", "});", "check('adds', function () {", "});"]
    assert _found({"pages/test/a.test.js": grouped})["count"] == 1


def test_a_page_with_inline_tests_an_infrastructure_test_and_a_shell_suite_are_counted() -> None:
    page = ["<script>", '    test("posts the body", function () {', "    });", "</script>"]
    infrastructure = ['run "the part is registered" {', "  command = plan", "}", 'run "two" {', "}"]
    shell = ["test_adds_a_row() {", "}", "function test_moves_a_row {", "}", '@test "sums" {', "}"]
    found = _found(
        {
            "pages/static/test/list.test.html": page,
            "infra/tests/part.tftest.hcl": infrastructure,
            "deploy/tests/check.sh": shell,
        }
    )

    assert found["by_directory"] == {"deploy": 3, "infra": 2, "pages": 1}
    assert "files_uncounted" not in found


def test_a_file_no_pattern_reads_is_said_and_not_a_silent_zero() -> None:
    found = _found(
        {
            "pages/test/bare.test.js": ["var assert = require('assert');", "assert.ok(run());"],
            "pages/test/data/sample.json": ['{"a": 1}'],
            "pages/test/harness.js": ["function load() {}"],
            "pages/test/list.test.js": ["it('adds', () => {});"],
        }
    )

    assert found == {"count": 1, "files": 4, "files_uncounted": 3, "by_directory": {"pages": 1}}
    line = outside_gate.report_lines([("B", {outside_gate.TESTS_OUTSIDE_GATE_KEY: found})])[0]
    assert "B: 1 test in 4 files (3 with no test declaration read) under `pages`" in line


# --- (b) a verb before one id is no part ---------------------------------------------------------


def test_a_verb_before_one_id_is_dropped_and_a_part_stays_its_annotation() -> None:
    for verb in ("fixed", "Repaired", "updated", "also"):
        line = f"{MARK} {verb} OneTest#testDelete — related to One.java: matcher NPE"
        assert _declared(line) == [("OneTest#testDelete", "One.java", ())], verb
        assert test_repairs.repaired_lines_unread_of_stream(_stream(line)) == []
    part = f"{MARK} part-a OneTest#testDelete — related to One.java: matcher NPE"
    assert _declared(part) == [("OneTest#testDelete", "One.java", ("part-a",))]


# --- (c) the two shapes that stayed unread -------------------------------------------------------


def test_prose_between_the_file_and_the_colon_is_part_of_the_reason() -> None:
    line = f"{MARK} OneTest#testAll — related to One.getAll, which getClosed delegates to: x"

    assert _declared(line) == [("OneTest#testAll", "One.getAll", ())]
    found = test_repairs.annotated_repairs_of_stream(_stream(line))[0]
    assert found["reason"] == "which getClosed delegates to: x"
    assert test_repairs.repaired_lines_unread_of_stream(_stream(line)) == []
    # A second file after the comma is no prose: this shape does not apply to it.
    assert test_repairs._FILE_PROSE.match("One.java, Two.java: x") is None
    assert test_repairs._FILE_PROSE.match("One.java, src/two/Two: x") is None


def test_an_unread_line_is_named_by_its_shape() -> None:
    no_related = "OneTest#testFind — exercises the changed behaviour: matcher NPE"
    uneven = "A#m1 / #m2 / #m3 — related to One.java / Two.java: stub"
    other = "now fixed OneTest#testFind — related to One.java: x"

    assert test_repairs.unread_shape(no_related) == "no_related_to"
    assert test_repairs.unread_shape(uneven) == "files_and_ids_differ"
    assert test_repairs.unread_shape(other) == "other"
    assert test_repairs.unread_shapes([no_related, other, no_related]) == {
        "no_related_to": 2,
        "other": 1,
    }
    assert test_repairs.LINES_UNREAD_SHAPES_KEY == "lines_unread_shapes"
