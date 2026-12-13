"""(a) A workspace named through a package manager's option - `npm -w <pkg>
run <script>`, `npm --workspace=<pkg> …`, `pnpm --filter <pkg> <script>` - stays in the
selection, so one workspace's duration does not bound another's. (b) The
shell tool's sentence on the bound says where an earlier run can be from: the session or
the run. (c) Durations between story children are not
carried (`run_durations`' note).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent import run_durations
from autonomous_agent.build_commands import build_selection
from autonomous_agent.nodes.test_preflight import _suite_key
from autonomous_agent.roles.sandbox import REPEAT_BOUND_SENTENCE
from tests.unit.test_aa855_a_hung_call_ends_early import _Scripted, _wrapper
from tests.unit.test_build_lock import _ledger

CWD = "/workspace"


def _selection(line: str) -> str | None:
    return build_selection(f"cd /workspace/repo-a && {line}", CWD)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("npm -w pkg-a run test:unit", "repo-a: npm run test:unit workspace=pkg-a"),
        ("npm --workspace=pkg-a run test:unit", "repo-a: npm run test:unit workspace=pkg-a"),
        ("npm --workspace pkg-a run test:unit", "repo-a: npm run test:unit workspace=pkg-a"),
        (
            "npm run test:unit -w pkg-a > /tmp/t.log 2>&1",
            "repo-a: npm run test:unit workspace=pkg-a",
        ),
        ("npm test -w pkg-a", "repo-a: npm test workspace=pkg-a"),
        ("pnpm --filter pkg-a test:unit", "repo-a: npm run test:unit workspace=pkg-a"),
        ("pnpm --filter=pkg-a run test:unit", "repo-a: npm run test:unit workspace=pkg-a"),
        ("pnpm -F pkg-a test", "repo-a: npm test workspace=pkg-a"),
        # Several workspaces are one selection in any order; all of them is its own.
        ("npm -w pkg-b -w pkg-a test", "repo-a: npm test workspace=pkg-a,pkg-b"),
        ("npm -w pkg-a -w pkg-b test", "repo-a: npm test workspace=pkg-a,pkg-b"),
        ("npm test --workspaces", "repo-a: npm test workspaces"),
        ("npm -ws run lint", "repo-a: npm run lint workspaces"),
        ("pnpm -r test", "repo-a: npm test workspaces"),
        # A narrowed run and a binary keep the workspace too.
        ("npm -w pkg-a test -- src/x.test.js", "repo-a: npm test workspace=pkg-a [narrowed]"),
        ("npx -w pkg-a jest", "repo-a: npx jest workspace=pkg-a"),
        ("pnpm --filter pkg-a exec jest", "repo-a: pnpm exec jest workspace=pkg-a"),
    ],
)
def test_a_workspace_named_through_an_option_stays_in_the_selection(
    line: str, expected: str
) -> None:
    assert _selection(line) == expected


def test_two_workspaces_scripts_are_two_selections_and_no_workspace_reads_as_before() -> None:
    one, other = _selection("npm -w pkg-a run test:unit"), _selection("npm -w pkg-b run test:unit")
    assert one != other
    assert _selection("pnpm --filter pkg-a test") != _selection("pnpm --filter pkg-b test")
    # The package's own script, and yarn's form, carry no workspace option.
    assert _selection("npm run test:unit") == "repo-a: npm run test:unit"
    assert _selection("yarn workspace pkg-a test") == "repo-a: yarn workspace pkg-a test"
    # An install in a workspace is no selection.
    assert _selection("npm -w pkg-a install") is None
    assert _selection("pnpm --filter pkg-a install") is None


def test_the_roots_package_file_does_not_judge_a_workspaces_script() -> None:
    """`pnpm --filter <pkg> <word>` runs the workspace's script: the directory's own package
    file, which has no such script, does not make it a binary."""

    def scripts(directory: str) -> dict[str, str]:
        return {"lint": "eslint ."}

    line = "cd /workspace/repo-a && pnpm --filter pkg-a test:unit"
    assert build_selection(line, CWD, scripts=scripts) == (
        "repo-a: npm run test:unit workspace=pkg-a"
    )
    # And it is a suite run to the preflight, in the directory it ran in,
    # with the workspace's word, so two workspaces are two suite keys.
    assert _suite_key(line, CWD, scripts) == "repo-a workspace=pkg-a"
    assert _suite_key("cd /workspace/repo-a && npm -w pkg-a test", CWD) == "repo-a workspace=pkg-a"


def _shell_description(tmp_path: Path) -> str:
    wrapper = _wrapper(_Scripted(1.0), _ledger(tmp_path, "developer[S-1]"))
    (shell,) = [t for t in wrapper.get_tools() if t.tool_name == "sandbox_shell"]
    return str(shell.tool_spec["description"])


def test_the_shell_tool_says_where_an_earlier_run_can_be_from(tmp_path: Path) -> None:
    description = _shell_description(tmp_path)
    assert "earlier in the session is ended" not in description
    assert REPEAT_BOUND_SENTENCE in description
    assert "earlier in the session or in the run is ended as probably hung" in REPEAT_BOUND_SENTENCE
    # One sentence of 31 words.
    assert REPEAT_BOUND_SENTENCE.count(". ") == 0 and REPEAT_BOUND_SENTENCE.endswith(".")
    assert len(REPEAT_BOUND_SENTENCE.split()) == 31


def test_durations_between_story_children_stay_not_carried() -> None:
    """Nothing is shared between children - the record names the preflight's role alone."""
    assert run_durations._PREFLIGHT_ROLE == "developer[test_preflight]"
    assert "Durations between story children are not carried" in (run_durations.__doc__ or "")
