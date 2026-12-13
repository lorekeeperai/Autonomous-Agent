"""The XML the pipeline and the harness read from disk is parsed without entity expansion."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from autonomous_agent.harness import corpus_overlay
from autonomous_agent.nodes import test_preflight

ROOT = Path(__file__).resolve().parents[2]

EXPANDING = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE suite [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>\n'
)


def test_a_surefire_report_with_entity_declarations_is_refused(tmp_path: Path) -> None:
    report = tmp_path / "TEST-x.xml"
    report.write_text(
        EXPANDING + '<testsuite><testcase classname="C" name="m">&b;</testcase></testsuite>',
        encoding="utf-8",
    )
    with pytest.raises(Exception) as caught:
        test_preflight._parse_xml(report)
    assert "Entit" in type(caught.value).__name__ or "DTD" in type(caught.value).__name__
    assert test_preflight._parsed_or_none(report, None) is None


def test_a_plain_surefire_report_is_still_read(tmp_path: Path) -> None:
    report = tmp_path / "TEST-x.xml"
    report.write_text('<testsuite><testcase classname="C" name="m"/></testsuite>', encoding="utf-8")
    root = test_preflight._parse_xml(report)
    assert [case.get("name") for case in root.iter("testcase")] == ["m"]


def test_a_root_pom_with_entity_declarations_gives_no_cache_entry() -> None:
    pom = (
        EXPANDING.replace("suite", "project")
        + "<project><groupId>g</groupId><artifactId>&b;</artifactId><version>1</version></project>"
    )
    assert corpus_overlay.parent_pom_override(pom) is None


def test_a_plain_root_pom_still_gives_its_cache_entry() -> None:
    pom = "<project><groupId>g.h</groupId><artifactId>a</artifactId><version>1</version></project>"
    entry = corpus_overlay.parent_pom_override(pom)
    assert entry is not None
    assert entry[0] == "repository/g/h/a/1/a-1.pom"


def test_the_safe_parser_is_a_runtime_dependency() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "defusedxml" in project["dependencies"]
