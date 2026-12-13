"""Fields of the facts dump.

`defaulted` per group in `x.search_code_scope`, an `x.run_spaces` block, `late_fetched` in
`x.blast_radius`, the re-ask outcome fields (`round`, `retried`, `reasoning_dropped`),
`declared_in_module` empty rather than absent, the first error line of an output-tool rejection,
the rejected fields per output tool and the segments' findings counted, the constant names of
`meta.deviations`, `reasoning_dropped` in `x.context_cleared`, `gate_width` /
`gate_early_baselines` in `meta`, and the harness log's `Connection pool is full` and usage-note
counts. A record without a field reads `not_applicable` with its reason. Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.flow_facts import (
    _context_cleared,
    _late_fetched,
    _meta,
    _reach,
    _repairs_facts,
    _run_spaces,
    _scope,
    _trace,
    harness_log_counts,
    search_code_scope_by_group,
)
from autonomous_agent.harness.scope_followup_facts import NO_BEHAVIOUR, NO_CHANGED, NO_SKETCHES
from tests.unit.dump_keys import named


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _reason(value: Any) -> str:
    assert isinstance(value, dict) and set(value) == {"not_applicable"}, value
    assert isinstance(value["not_applicable"], str) and value["not_applicable"]
    return str(value["not_applicable"])


# --- `defaulted` per group ---------------------------------------------------------------------


def _attempt(role: str, **args: Any) -> dict[str, Any]:
    return {"node": "tool", "phase": "attempt", "role": role, "tool": "search_code", "args": args}


def _defaulted(role: str) -> dict[str, Any]:
    return {"node": "search_scope", "phase": "defaulted", "role": role, "tool": "search_code"}


def test_search_code_scope_counts_the_defaulted_calls_per_group(tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    _write(
        trace,
        [
            _attempt("architect_design", query="a", space_ids=["space-one"]),
            _attempt("architect_design[research-1.1]", query="b"),
            _defaulted("architect_design[research-1.1]"),
            _attempt("architect_design[research-1.1]", query="c"),
            _defaulted("architect_design[research-1.1]"),
            _attempt("architect_design[research-2.1]", query="d"),
            _attempt("developer[S-1]", query="e", space_ids=["space-one"]),
        ],
    )
    groups = search_code_scope_by_group(trace)
    assert groups is not None
    architect = groups["architect_design"]
    assert architect["researchers"] == {
        "agents": 2,
        "calls": 3,
        "scoped": 0,
        "defaulted": 2,
        "scope": "scoped 0 of 3, defaulted 2",
    }
    assert architect["role"]["defaulted"] == 0 and architect["role"]["scope"] == "scoped 1 of 1"
    assert architect["total"]["defaulted"] == 2
    assert architect["total"]["scope"] == "scoped 1 of 4, defaulted 2"
    assert groups["developer"]["children"]["defaulted"] == 0


# --- run_spaces ----------------------------------------------------------------------------------


def test_the_run_spaces_block_is_the_resolved_event() -> None:
    event = {
        "node": "run_spaces",
        "phase": "resolved",
        "role": "pipeline",
        "corpus": 12,
        "space_ids": 10,
        "spaces_unmatched": 2,
    }
    assert _run_spaces([event]) == {"corpus": 12, "space_ids": 10, "spaces_unmatched": 2}
    older = _run_spaces([{"node": "model", "phase": "call", "role": "business"}])
    assert "run_spaces" in _reason(older)
    assert _run_spaces(None) is None


# --- late_fetched in x.blast_radius --------------------------------------------------------------


def _reach_event(**extra: Any) -> dict[str, Any]:
    return {
        "node": "blast_radius",
        "phase": "reach",
        "role": "architect_design",
        "affected": 3,
        "covered": [],
        "dismissed": [],
        "unaddressed": [],
        **extra,
    }


def test_the_late_fetch_is_in_the_blast_radius_block() -> None:
    late = {
        "node": "blast_radius",
        "phase": "late_fetch",
        "role": "architect_design",
        "late_fetched": ["svc-a@main", "svc-b@main"],
        "pages": 4,
        "affected": ["svc-c@main"],
        "errors": 1,
    }
    events = [late, _reach_event(late_fetched=["svc-a@main", "svc-b@main"])]
    assert _late_fetched(events) == {
        "seeds": ["svc-a@main", "svc-b@main"],
        "pages": 4,
        "affected": ["svc-c@main"],
        "errors": 1,
    }
    reach = _reach(events)
    assert reach is not None
    assert reach["architect_design"]["late_fetched"] == ["svc-a@main", "svc-b@main"]


def test_a_run_that_fetched_nothing_late_reads_empty_and_an_older_one_says_why() -> None:
    # The reach event carries the key and no seed was fetched late: empty, not absent.
    none_late = [_reach_event(late_fetched=[])]
    assert _late_fetched(none_late) == {"seeds": [], "pages": 0, "affected": [], "errors": 0}
    # A reach event without the key: nothing is known about a late fetch.
    older = [_reach_event()]
    assert "AA-680" in _reason(_late_fetched(older))
    reach = _reach(older)
    assert reach is not None
    assert "AA-680" in _reason(reach["architect_design"]["late_fetched"])
    assert "AA-680" in _reason(_late_fetched([]))


def test_collect_holds_the_late_fetch_beside_prefetch_and_reach(tmp_path: Path) -> None:
    run = tmp_path / "benchmark-synthetic"
    _write(run / "aa-runs" / "task-x-1" / "trace.jsonl", [_reach_event(late_fetched=[])])
    x = flow_facts.collect(run)["x"]
    assert set(x["blast_radius"]) == {"prefetch", "reach", "late_fetched"}
    assert x["blast_radius"]["late_fetched"]["seeds"] == []
    assert "run_spaces" in _reason(x["run_spaces"])


# --- the re-ask outcome fields -------------------------------------------------------------------


def _scope_reask(**extra: Any) -> dict[str, Any]:
    return {
        "node": "architect_design",
        "phase": "scope_reask",
        "issues": [{"kind": "unwritten_undecided", "surface": "svc-a", "term": "a term"}],
        "taken": True,
        "left": [],
        **extra,
    }


def test_the_design_reask_carries_its_round_and_what_the_call_took() -> None:
    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "in_scope": []}
    scope = _scope(
        [
            gate,
            _scope_reask(round=1, retried=True, reasoning_dropped=3),
            _scope_reask(round=2, retried=False, reasoning_dropped=0, retry_error="refused"),
        ]
    )
    assert scope is not None
    # The stories the answer dropped: these events carry no such field.
    undropped = {"not_applicable": "recorded before AA-860: the answer's stories were not compared"}
    # The merged stories and the sketch before the ask, likewise.
    later = {
        "merged_stories": {
            "not_applicable": "recorded before AA-874: a merged story was listed as dropped"
        },
        "before": {
            "not_applicable": "recorded before AA-874: the sketch the ask was put to was not "
            "recorded"
        },
        # What the answer changed, the behaviour a merge lost and where the round's sketches
        # are kept - these events carry none of them.
        "changed": {"not_applicable": NO_CHANGED},
        "beside_entries": {"not_applicable": NO_CHANGED},
        "dropped_behaviour": {"not_applicable": NO_BEHAVIOUR},
        "sketches": {"not_applicable": NO_SKETCHES},
    }
    assert scope["design_reask"] == {
        "issues": 1,
        "taken": True,
        "left": 0,
        "round": 1,
        "retried": True,
        "reasoning_dropped": 3,
        "dropped_stories": undropped,
        **later,
    }
    assert scope["design_refusal"] == {
        "issues": 1,
        "taken": True,
        "left": 0,
        "round": 2,
        "retried": False,
        "reasoning_dropped": 0,
        "retry_error": "refused",
        "dropped_stories": undropped,
        **later,
    }


def test_a_reask_recorded_before_the_outcome_fields_says_why() -> None:
    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "in_scope": []}
    scope = _scope([gate, _scope_reask()])
    assert scope is not None
    reask = scope["design_reask"]
    assert (reask["issues"], reask["taken"], reask["left"]) == (1, True, 0)
    assert "AA-640" in _reason(reask["round"])
    assert "AA-657" in _reason(reask["retried"])
    assert "AA-657" in _reason(reask["reasoning_dropped"])
    assert "retry_error" not in reask


# --- declared_in_module --------------------------------------------------------------------------


def test_declared_in_module_is_empty_rather_than_absent() -> None:
    facts = _repairs_facts({"related": [], "declared": ["T#a"]})
    assert facts is not None and facts["declared_in_module"] == []
    resolved = [{"declared": "T#a (module-a)", "module": "module-a", "test": "pkg.T#a"}]
    kept = _repairs_facts({"declared": ["pkg.T#a"], "declared_in_module": resolved})
    assert kept is not None and kept["declared_in_module"] == resolved


# --- output-tool rejections ----------------------------------------------------------------------

HEADING = "Validation failed for StoryDetails. Please fix the following errors:"
TOO_LONG = "- Field 'stories -> 2 -> description': String should have at most 2400 characters"
NOT_AN_ID = "- Field 'stories -> 1 -> emits': Value error, 1 entry is not an identifier ('a b')"


def _result(seq: int, tool: str, **extra: Any) -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": "architect_design[segment-1]",
        "seq": seq,
        "tool": tool,
        **extra,
    }


def _rejections(x_dir: Path) -> None:
    _write(
        x_dir / "trace.jsonl",
        [
            _result(1, "StoryDetails", ok=False, error=f"{HEADING}\n{TOO_LONG}\n{NOT_AN_ID}"),
            _result(2, "StoryDetails", ok=False, error=f"{HEADING}\n{TOO_LONG}"),
            _result(3, "StoryDetails", ok=True),
            _result(4, "PlanSketch", ok=False, error=HEADING),
            _result(5, "sandbox_shell", ok=False, exit_code=2, error="no such file"),
            {
                "node": "segment",
                "phase": "description_truncated",
                "role": "architect_design",
                "segment": 1,
                "stories": [{"story": "S-1", "from": 2500, "to": 2300}, {"story": "S-2"}],
            },
            {
                "node": "segment",
                "phase": "emits_not_identifiers",
                "role": "architect_design",
                "segment": 2,
                "reasked": 1,
                "stories": [{"story": "S-3", "entries": 2}, {"story": "S-4", "entries": 1}],
            },
        ],
    )


def test_an_output_tool_rejection_carries_its_first_error_line(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _rejections(x_dir)
    trace = _trace(x_dir)
    assert trace is not None
    first, second, bare, shell = trace["tool_errors"]["events"]
    # The heading is unchanged; the line under it says what was refused.
    assert first["first_line"] == HEADING and first["first_error"] == TOO_LONG
    assert second["first_error"] == TOO_LONG
    assert "heading" in _reason(bare["first_error"])
    # Any other kind of failure has one line: nothing is added to it.
    assert shell["first_line"] == "no such file" and "first_error" not in shell


def test_the_rejected_fields_and_the_segment_findings_are_counted(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _rejections(x_dir)
    trace = _trace(x_dir)
    assert trace is not None
    details = trace["output_tools"]["StoryDetails"]
    assert (details["ok"], details["failed"], details["truncated"]) == (1, 2, 2)
    assert details["rejected_fields"] == {"description": 2, "emits": 1}
    assert trace["output_tools"]["PlanSketch"]["rejected_fields"] == {}
    want = {
        "description_truncated": {"events": 1, "stories": 2},
        # The event carries `reasked` and no distinct `entries` total.
        "emits_not_identifiers": {
            "events": 1,
            "stories": 2,
            "entries": 3,
            "entries_distinct": {"not_applicable": flow_facts.NO_ONCE_PER_ENTRY_TOTALS},
            "stories_reasked": 1,
            # The same total read across events, and the segments answered again.
            "entries_distinct_across_events": {
                "not_applicable": flow_facts.NO_ONCE_PER_ENTRY_TOTALS
            },
            "segments_repeated": 0,
        },
    }
    assert named(trace["segment_findings"], want) == want


def test_a_trace_without_segment_findings_counts_zero(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _write(x_dir / "trace.jsonl", [_result(1, "StoryDetails", ok=True)])
    trace = _trace(x_dir)
    assert trace is not None
    want = {
        "description_truncated": {"events": 0, "stories": 0},
        "emits_not_identifiers": {
            "events": 0,
            "stories": 0,
            "entries": 0,
            "entries_distinct": 0,
            "stories_reasked": 0,
            "entries_distinct_across_events": 0,
            "segments_repeated": 0,
        },
    }
    assert named(trace["segment_findings"], want) == want
    assert "rejected_fields" not in trace["output_tools"]["StoryDetails"]


# --- context/cleared -----------------------------------------------------------------------------


def test_a_clearing_carries_the_reasoning_it_dropped() -> None:
    cleared = {
        "node": "context",
        "phase": "cleared",
        "role": "developer[S-1]",
        "context_tokens": 100_500,
        "results": 4,
        "chars_before": 9000,
        "chars_after": 2000,
        "kept_latest_views": 1,
    }
    new, old = _context_cleared([{**cleared, "reasoning_dropped": 2}, cleared])
    assert new["reasoning_dropped"] == 2 and new["results"] == 4
    assert "AA-678" in _reason(old["reasoning_dropped"])


# --- run-meta.json: the gate width, the deviations' constants -------------------------------------


def _run_meta(run: Path, **meta: Any) -> None:
    run.mkdir(parents=True, exist_ok=True)
    (run / "run-meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_meta_carries_the_gate_width_and_the_early_baselines(tmp_path: Path) -> None:
    _run_meta(tmp_path / "new", gate_width=3, gate_early_baselines=False)
    new = _meta(tmp_path / "new")
    assert new is not None
    assert new["gate_width"] == 3 and new["gate_early_baselines"] is False
    _run_meta(tmp_path / "old", task="task")
    old = _meta(tmp_path / "old")
    assert old is not None
    assert "gate_width" in _reason(old["gate_width"])
    assert "gate_early_baselines" in _reason(old["gate_early_baselines"])


def test_each_deviation_is_named_by_its_constant(tmp_path: Path) -> None:
    from autonomous_agent.harness import abx_harness
    from autonomous_agent.harness import arm_run as abx_benchmark

    built = abx_benchmark.start_repo_override_deviation("repo-a")
    sentences = [
        abx_harness.BLAST_RADIUS_DEVIATION,
        "a sentence no constant spells",
        abx_benchmark.AGENTCORE_BACKEND_DEVIATION,
        built,
        abx_harness.contained_arms_deviation(None),
    ]
    _run_meta(tmp_path / "run", deviations=sentences)
    meta = _meta(tmp_path / "run")
    assert meta is not None
    assert meta["deviations"] == sentences
    names = meta["deviation_names"]
    assert names[0] == "BLAST_RADIUS_DEVIATION"
    assert "constant" in _reason(names[1])
    assert names[2] == "AGENTCORE_BACKEND_DEVIATION"
    assert names[3] == "START_REPO_OVERRIDE_DEVIATION_PREFIX"
    # A template whose clause the launch rendered is named by the template.
    assert sentences[4] != abx_harness.CONTAINED_ARMS_DEVIATION
    assert names[4] == "CONTAINED_ARMS_DEVIATION"
    _run_meta(tmp_path / "bare", task="task")
    bare = _meta(tmp_path / "bare")
    assert bare is not None and "deviations" in _reason(bare["deviation_names"])


# --- the harness log's two counts ----------------------------------------------------------------

POOL = "WARNING urllib3.connectionpool: Connection pool is full, discarding connection: host-a"
NOTE = "[task-a] arm x trial 1: > note: usage - the per-role harvest accounts for 10 billed tokens"


def test_the_harness_log_counts_come_from_the_run_directory(tmp_path: Path) -> None:
    run = tmp_path / "benchmark-synthetic"
    run.mkdir()
    (run / "harness.log").write_text(f"{POOL}\nplain\n{POOL}\n{NOTE}\n", encoding="utf-8")
    assert harness_log_counts(run) == {
        "sources": ["harness.log"],
        "connection_pool_full": 2,
        "usage_notes": 1,
    }
    assert flow_facts.collect(run)["run"]["harness_log"]["connection_pool_full"] == 2


def test_an_agentcore_record_is_counted_from_its_archived_log(tmp_path: Path) -> None:
    run = tmp_path / "benchmark-synthetic-agentcore"
    run.mkdir()
    archive = run / "agentcore-orchestrator-inv-1.log"
    archive.write_text(f"2026-01-01T00:00:00+00:00 {POOL}\necho\n", encoding="utf-8")
    assert harness_log_counts(run) == {
        "sources": ["agentcore-orchestrator-inv-1.log"],
        "connection_pool_full": 1,
        "usage_notes": 0,
    }
    # The harness-only file beside it is an excerpt of the archive: never a second count.
    (run / "agentcore-harness-inv-1.log").write_text(f"{POOL}\n{NOTE}\n", encoding="utf-8")
    assert harness_log_counts(run)["sources"] == ["agentcore-orchestrator-inv-1.log"]
    assert harness_log_counts(run)["connection_pool_full"] == 1


def test_a_run_without_a_harness_log_says_why(tmp_path: Path) -> None:
    run = tmp_path / "benchmark-synthetic"
    run.mkdir()
    assert "harness.log" in _reason(harness_log_counts(run))
