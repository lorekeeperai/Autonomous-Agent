"""An ava failure whose title cannot be separated is compared by count.

ava appends the assertion's message to the title on its ``[fail]:`` line; the title is the longest
prefix of that line that also stands alone as a line (the heading of the failure's detail block).
With no such heading the whole line - message included - would be the failing id, and the same test
failing with another message would read as a regression by title. Such a line yields no title: the
row's failing ids stay positions in a count and the row says ``comparison: count-only``.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.node_gate import _compare, outcomes, summary_failure_titles
from tests.harness.gate_rows_support import canned, run_gate_over


def ava_without_heading(message: str) -> str:
    return (
        "  ✔ adds two numbers\n"
        f"  ✘ [fail]: rejects a negative amount {message}\n"
        "  ─\n\n"
        "  1 test failed\n"
        "  1 test passed\n"
    )


AVA_HEADED = (
    "  ✘ [fail]: rejects a negative amount Expected a rejection\n"
    "  ✘ [fail]: rounds half up\n"
    "  ─\n\n"
    "  rejects a negative amount\n\n"
    "  Expected a rejection\n\n"
    "  rounds half up\n\n"
    "  2 tests failed\n"
)


def test_a_fail_line_without_a_standalone_heading_has_no_title() -> None:
    assert summary_failure_titles(ava_without_heading("Expected a rejection")) == [""]


def test_headed_failures_keep_their_titles_with_or_without_a_message() -> None:
    assert summary_failure_titles(AVA_HEADED) == ["rejects a negative amount", "rounds half up"]


def test_the_untitled_failure_keeps_a_position_not_its_message(tmp_path: Path) -> None:
    found, source = outcomes("svc", tmp_path, ava_without_heading("Expected a rejection"), 1, 0.0)
    assert source == "summary"
    assert found == {"svc::summary::passed 1": "pass", "svc::summary::failed 1": "fail"}


def test_one_untitled_failure_makes_the_whole_row_positions(tmp_path: Path) -> None:
    text = AVA_HEADED.replace("  rounds half up\n\n", "")
    found, _ = outcomes("svc", tmp_path, text, 1, 0.0)
    assert sorted(found) == ["svc::summary::failed 1", "svc::summary::failed 2"]


def test_a_changed_message_is_no_regression(tmp_path: Path) -> None:
    def side(message: str) -> dict[str, str]:
        return outcomes("svc", tmp_path, ava_without_heading(message), 1, 0.0)[0]

    out = _compare("svc", side("Expected 3, got 4"), side("Expected a rejection"))
    assert out == {"regressions": [], "newly_passing": [], "comparison": "count-only"}


def test_the_gate_row_reads_count_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = outcomes("svc", tmp_path, ava_without_heading("Expected a rejection"), 1, 0.0)[0]
    run = canned(ava_without_heading("Expected 3, got 4"), exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": baseline})
    row = g.by_service["svc"]
    assert (row["failures"], row["source"]) == (1, "summary")
    assert row["regressions"] == [] and row["comparison"] == "count-only"


def test_no_gate_row_test_reads_reports_from_the_working_directory() -> None:
    """A report search rooted at the cwd finds a recorded run's junit files."""
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(Path(__file__).parent.glob("test_*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "outcomes(" in line and ('Path(".")' in line or "Path.cwd()" in line)
        if "offenders" not in line and "in line" not in line
    ]
    assert offenders == []
