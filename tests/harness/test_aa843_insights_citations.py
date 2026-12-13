"""The insights check finds a cited figure after a shift, and an entry may cite a heading instead
of a line.

A paragraph inserted in the middle of a cited document moves every later cited line. The document
says nothing different, so the check warns (`moved`: the insight, the figure, the cited line
and the line where the figure stands) and stays green; `check --fix-lines` prints the corrected
line numbers as a diff and writes nothing. A figure in none of the cited files still fails. A
citation `path#heading-slug` is scoped to that section and does not move at all.

Every tree is synthetic.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.harness.insights_tool import insights

FIGURES = "side total $12.50 in 03:20, recall 0.75"
SOURCE_LINES = [
    "# Source",  # 1
    "",
    "Opening words.",
    "",
    "## First part",  # 5
    "",
    *[f"filler {n}" for n in range(1, 9)],  # 7..14
    "",
    "## Side totals (first run)",  # 16
    "",
    f"The run: {FIGURES}.",  # 18
    "",
    "## Later part",  # 20
    "",
    *[f"closing {n}" for n in range(1, 13)],  # 22..33
    "The later run cost $77.00.",  # 34
]
FIGURE_LINE = 18
PARAGRAPH = [f"An inserted sentence, number {n}." for n in range(1, 13)]

ENTRY = """\
### I-01 — Do the first thing

- **Category:** Layout
- **Tip:** Do the first thing; it buys a shorter run.
- **Example:** run `one` cost $12.50 and took 03:20 with recall **0.75** (10/11/2026).
- **Evidence:** `docs/source.md:18` (the totals)
- **Strength:** observed once
- **Dates:** first recorded 09/11/2026 · last confirmed 10/11/2026
"""
BY_HEADING = ENTRY.replace("`docs/source.md:18`", "`docs/source.md#side-totals-first-run`")


def document(entry: str = ENTRY) -> str:
    return (
        "# Insights\n\n## How to read\n\ntext\n\n## Summary\n\n"
        "| id | Tip | Category | Strength | Last confirmed |\n"
        "|---|---|---|---|---|\n"
        "| I-01 | Do the first thing | Layout | observed once | 10/11/2026 |\n"
        "\n## Layout\n\n"
        + entry
        + "\n## Retired\n\nNone.\n\n## Refresh log\n\n- 10/11/2026: first.\n"
    )


def tree(root: Path, entry: str = ENTRY, source: list[str] | None = None) -> Path:
    (root / "docs").mkdir(parents=True, exist_ok=True)
    lines = SOURCE_LINES if source is None else source
    (root / "docs" / "source.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    target = root / ".sdd" / "insights.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document(entry), encoding="utf-8")
    return target


def inserted(at: int, lines: list[str] | None = None) -> list[str]:
    """The source with the paragraph inserted before line `at` (1-based)."""
    base = SOURCE_LINES if lines is None else lines
    return [*base[: at - 1], *PARAGRAPH, "", *base[at - 1 :]]


# ------------------------------------------------------------------------------ a shifted line


def test_a_citation_shifted_by_an_inserted_paragraph_warns_and_passes(tmp_path: Path) -> None:
    doc = tree(tmp_path)
    assert insights.check(doc, root=tmp_path).warnings == []
    doc = tree(tmp_path, source=inserted(9))
    report = insights.check(doc, root=tmp_path)
    assert report.errors == [] and report.ok
    now = FIGURE_LINE + len(PARAGRAPH) + 1
    for figure in ("$12.50", "03:20", "0.75"):
        found = [w for w in report.warnings if f"`{figure}`" in w]
        assert len(found) == 1, (figure, report.warnings)
        warning = found[0]
        assert warning.startswith("I-01: moved"), warning
        assert "`docs/source.md:18`" in warning and f"line {now}" in warning, warning
    assert [(m.ident, m.figure, m.link, m.cited, m.nearest) for m in report.moved] == [
        ("I-01", figure, "docs/source.md", 18, now) for figure in ("$12.50", "03:20", "0.75")
    ]
    assert insights.main(["check", str(doc), "--root", str(tmp_path)]) == 0


def test_a_figure_gone_from_every_cited_file_still_fails(tmp_path: Path) -> None:
    gone = [line.replace("$12.50", "$13.00") for line in inserted(9)]
    report = insights.check(tree(tmp_path, source=gone), root=tmp_path)
    assert any(e.startswith("I-01:") and "`$12.50`" in e for e in report.errors), report.errors
    assert not any("$12.50" in w for w in report.warnings)
    # The two figures that only moved are warnings beside the failure, not failures.
    assert len(report.errors) == 1 and len(report.moved) == 2
    assert insights.main(["check", str(tmp_path / ".sdd/insights.md"), "--root", str(tmp_path)])


def test_a_figure_in_another_file_than_the_cited_ones_fails(tmp_path: Path) -> None:
    doc = tree(tmp_path, source=[line.replace("$12.50", "$13.00") for line in SOURCE_LINES])
    (tmp_path / "docs" / "elsewhere.md").write_text("It cost $12.50.\n", encoding="utf-8")
    errors = insights.check(doc, root=tmp_path).errors
    assert any(e.startswith("I-01:") and "`$12.50`" in e for e in errors), errors


def test_the_nearest_occurrence_to_the_cited_line_is_the_one_named(tmp_path: Path) -> None:
    twice = [*SOURCE_LINES, "", "Once more: $12.50."]
    report = insights.check(tree(tmp_path, source=inserted(9, twice)), root=tmp_path)
    moved = {m.figure: m.nearest for m in report.moved}
    assert moved["$12.50"] == FIGURE_LINE + len(PARAGRAPH) + 1


# ------------------------------------------------------------------------------ --fix-lines


def test_fix_lines_prints_the_corrected_line_numbers_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tree(tmp_path, source=inserted(9))
    before = doc.read_text(encoding="utf-8")
    now = FIGURE_LINE + len(PARAGRAPH) + 1
    assert insights.main(["check", str(doc), "--root", str(tmp_path), "--fix-lines"]) == 0
    out = capsys.readouterr().out
    assert "-- **Evidence:** `docs/source.md:18` (the totals)" in out, out
    assert f"+- **Evidence:** `docs/source.md:{now}` (the totals)" in out, out
    assert doc.read_text(encoding="utf-8") == before  # a dry run

    old, new, report = insights.fix_lines(doc, root=tmp_path)
    assert old == before and [(f.link, f.cited, f.corrected) for f in report.fixes] == [
        ("docs/source.md", 18, now)
    ]
    doc.write_text(new, encoding="utf-8")
    after = insights.check(doc, root=tmp_path)
    assert after.errors == [] and after.warnings == [] and after.moved == []


def test_fix_lines_on_a_document_with_nothing_moved_prints_no_diff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tree(tmp_path)
    assert insights.main(["check", str(doc), "--root", str(tmp_path), "--fix-lines"]) == 0
    out = capsys.readouterr().out
    assert "@@" not in out and "no citation moved" in out, out


def test_each_of_two_links_into_one_file_is_corrected_to_its_own_figures(tmp_path: Path) -> None:
    entry = ENTRY.replace("(10/11/2026)", "(10/11/2026); the later run cost $77.00").replace(
        "`docs/source.md:18` (the totals)", "`docs/source.md:18` · `docs/source.md:34`"
    )
    doc = tree(tmp_path, entry=entry)
    assert insights.check(doc, root=tmp_path).warnings == []
    doc = tree(tmp_path, entry=entry, source=inserted(3))
    _, new, report = insights.fix_lines(doc, root=tmp_path)
    shift = len(PARAGRAPH) + 1
    assert sorted((f.cited, f.corrected) for f in report.fixes) == [
        (18, 18 + shift),
        (34, 34 + shift),
    ]
    assert f"`docs/source.md:{18 + shift}` · `docs/source.md:{34 + shift}`" in new


# ------------------------------------------------------------------------- a heading citation


@pytest.mark.parametrize(
    ("title", "slug"),
    [
        ("Side totals (first run)", "side-totals-first-run"),
        (
            "Feature: A and B cost, third file (note 12/4)",
            "feature-a-and-b-cost-third-file-note-124",
        ),
        ("The `--flag` option & its *default*", "the---flag-option--its-default"),
        ("A [linked](https://example.invalid/x) title", "a-linked-title"),
        ("snake_case and kebab-case stay", "snake_case-and-kebab-case-stay"),
        ("Trailing hashes ##", "trailing-hashes"),
    ],
)
def test_the_slug_of_a_heading_is_the_renderers(title: str, slug: str) -> None:
    assert insights.heading_slug(title) == slug


def test_a_repeated_heading_takes_a_numbered_slug_and_a_fenced_line_is_no_heading() -> None:
    lines = ["# Top", "## Part", "a", "```", "## Not a heading", "```", "## Part", "b", "# End"]
    found = insights.sections_of(lines)
    assert list(found) == ["top", "part", "part-1", "end"]
    assert found["part"] == (2, 6)  # up to the next heading of its level, the fence included
    assert found["part-1"] == (7, 8)
    assert found["top"] == (1, 8)  # a section holds its sub-sections


def test_a_heading_citation_passes_and_survives_an_insertion_above_it(tmp_path: Path) -> None:
    report = insights.check(tree(tmp_path, entry=BY_HEADING), root=tmp_path)
    assert report.errors == [] and report.warnings == []
    for at in (3, 9, 18, 19):  # above the section, and inside it on either side of the figure
        report = insights.check(
            tree(tmp_path, entry=BY_HEADING, source=inserted(at)), root=tmp_path
        )
        assert report.errors == [] and report.warnings == [] and report.moved == [], at


def test_a_missing_heading_fails_and_is_named(tmp_path: Path) -> None:
    entry = BY_HEADING.replace("#side-totals-first-run", "#side-totals-second-run")
    errors = insights.check(tree(tmp_path, entry=entry), root=tmp_path).errors
    assert any(
        e.startswith("I-01:") and "`docs/source.md#side-totals-second-run`" in e and "heading" in e
        for e in errors
    ), errors


def test_a_heading_citation_to_a_missing_file_fails(tmp_path: Path) -> None:
    entry = BY_HEADING.replace("docs/source.md#", "docs/absent.md#")
    errors = insights.check(tree(tmp_path, entry=entry), root=tmp_path).errors
    assert any(e.startswith("I-01:") and "docs/absent.md" in e for e in errors), errors


def test_a_figure_outside_the_cited_section_fails(tmp_path: Path) -> None:
    """The section is the scope: a heading does not move, so there is no shift to forgive."""
    entry = BY_HEADING.replace("#side-totals-first-run", "#later-part")
    report = insights.check(tree(tmp_path, entry=entry), root=tmp_path)
    assert any(e.startswith("I-01:") and "`$12.50`" in e for e in report.errors), report.errors
    assert report.moved == []


def test_a_line_and_a_heading_may_be_cited_together(tmp_path: Path) -> None:
    entry = ENTRY.replace("(10/11/2026)", "(10/11/2026); the later run cost $77.00").replace(
        "`docs/source.md:18` (the totals)", "`docs/source.md#later-part` · `docs/source.md:18`"
    )
    report = insights.check(tree(tmp_path, entry=entry), root=tmp_path)
    assert report.errors == [] and report.warnings == []


# -------------------------------------------------------------------------------- the formats


# ------------------------------------------------------------------------ the shipped document


# -------------------------------------------------------------------------------- the formats

#: What a description of the check names: both citation forms, the dry run and its warning.
PHRASES = ("path:line", "path#heading-slug", "--fix-lines", "moved")


def test_the_module_describes_both_citations_and_the_dry_run() -> None:
    text = insights.__doc__ or ""
    for phrase in PHRASES:
        assert phrase in text, phrase
