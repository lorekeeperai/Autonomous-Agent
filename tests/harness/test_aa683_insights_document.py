"""The shipped insights document passes its own check: every evidence file it cites exists."""

from __future__ import annotations

from tests.harness.insights_tool import insights
from tests.unit.test_aa683_insights_document import DOC, ROOT


def test_the_shipped_document_passes_its_own_check() -> None:
    report = insights.check(DOC, root=ROOT)
    assert report.errors == [], "\n".join(report.errors)
    assert report.insights >= len(insights.CATEGORIES)
