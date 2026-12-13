"""The consumers lookup stays inside the run's corpus; the identifier cap is per story.

`search_code` runs over the whole store, and a store may hold several corpora. The gate derives the
run's corpus from what the pipeline already knows — the estate's bare repositories
(`Settings.estate_source`) or, on a workspace that is one repository, its directories — drops the hits
outside it (`consumers_outside_corpus`, counted, never listed) and drops nothing when the corpus
cannot be known. `AA_EMITS_LOOKUP_MAX` bounds each story's identifiers, not the design's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    consumers_by_name,
    render_consumers_page,
    run_corpus,
)
from autonomous_agent.grounding.prefetch import PREFETCH_KEY
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from tests.unit.test_design_gate import GUIDANCE

HITS = (
    "alpha-service@main::lib.events.publish#1\n"
    "beta-reports@main::handlers.onPaid#2\n"
    "zeta-foreign@main::other.Thing#3\n"
    "zeta-other@main::other.More#4\n"
)


def _caller(calls: list[str]) -> Any:
    def caller(identifier: str) -> str:
        calls.append(identifier)
        return HITS

    return caller


def _story(sid: str, **overrides: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
        "writes_under": ["alpha-service/src/"],
    }
    return UserStory(**{**base, **overrides})


def _design(*stories: UserStory) -> Design:
    return Design(
        markdown="# d",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


def _ledger(tmp_path: Path) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    return led


def _mono(root: Path) -> Path:
    """A workspace that is one repository holding the corpus as directories."""
    (root / ".git").mkdir(parents=True)
    for name in ("alpha-service", "beta-reports", ".hidden"):
        (root / name).mkdir()
    (root / "README.md").write_text("x", encoding="utf-8")
    return root


def test_a_foreign_space_is_dropped_and_counted() -> None:
    report = consumers_by_name(
        [("paid_event", "S-1")],
        _caller([]),
        own_surfaces={"alpha-service"},
        cap=5,
        corpus={"alpha-service", "beta-reports"},
    )
    assert report.consumers == {
        "beta-reports": {"paid_event": ["beta-reports@main::handlers.onPaid#2"]}
    }
    assert report.outside_corpus == 2 and report.inside_hits == 1
    page = render_consumers_page(report, [("paid_event", "S-1")])
    assert "2 hit(s) outside the run's corpus dropped" in page
    assert "zeta-foreign" not in page, "counted, never listed"


def test_an_unknown_corpus_changes_nothing() -> None:
    for corpus in (None, set(), {"no-hit-names-this"}):
        report = consumers_by_name(
            [("paid_event", "S-1")],
            _caller([]),
            own_surfaces={"alpha-service"},
            cap=5,
            corpus=corpus,
        )
        assert sorted(report.consumers) == ["beta-reports", "zeta-foreign", "zeta-other"]
        assert report.outside_corpus == 0


def test_the_cap_is_per_story() -> None:
    calls: list[str] = []
    identifiers = [("a1", "S-1"), ("a2", "S-1"), ("a3", "S-1"), ("b1", "S-2"), ("b2", "S-2")]
    report = consumers_by_name(identifiers, _caller(calls), own_surfaces=set(), cap=2)
    assert calls == ["a1", "a2", "b1", "b2"]
    assert report.truncated == ["a3"] and report.looked_up == 4


def test_run_corpus_reads_the_estate_or_a_single_repository(tmp_path: Path) -> None:
    mono = _mono(tmp_path / "wt")
    assert run_corpus(str(mono), None) == {"alpha-service", "beta-reports"}
    # A members root (not a repository) without an estate source: the corpus is unknown.
    root = tmp_path / "trial"
    (root / "alpha-service" / ".git").mkdir(parents=True)
    (root / "scratch" / "beta-reports" / ".git").mkdir(parents=True)
    assert run_corpus(str(root), None) is None
    # With the estate's bare repositories: their names, and the workspace's own clones.
    estate = tmp_path / "estate"
    for name in ("alpha-service.git", "beta-reports.git", "gamma-ui.git"):
        (estate / name).mkdir(parents=True)
    assert run_corpus(str(root), str(estate)) == {"alpha-service", "beta-reports", "gamma-ui"}
    # Nothing readable: unknown, never a raise.
    assert run_corpus("", None) is None
    assert run_corpus(str(tmp_path / "missing"), str(tmp_path / "nowhere")) is None


async def test_the_gate_drops_the_foreign_space_from_the_event_and_the_reach_record(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    led["workspace"] = str(_mono(tmp_path / "wt"))
    led[PREFETCH_KEY] = {"pages": []}
    design = _design(_story("S-1", emits=["paid_event"]))
    gate = build_design_gate(led, search_caller=_caller([]), emits_lookup_max=10)
    await gate.invoke_async(design.model_dump_json(), led)
    trace = read_trace(led)
    event = next(
        e for e in trace if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert sorted(event["consumers"]) == ["beta-reports"]
    assert event["consumers_outside_corpus"] == 2
    assert not any("zeta-" in f["text"] for f in event["findings"])
    reach = next(e for e in trace if e["node"] == "blast_radius" and e.get("phase") == "reach")
    assert [r["service"] for r in reach["unaddressed"]] == ["beta-reports"]
