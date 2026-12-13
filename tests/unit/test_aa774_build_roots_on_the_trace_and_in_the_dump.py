"""The resolved build roots are on a trace event and in the dump.

The list the parallel-build rule reads is resolved and kept on the ledger. Every resolution that
changes the ledger's list writes one `build_roots`/`resolved` event; the dump's
`trace.build_roots` lists the last list and how many resolutions changed it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.guardrails.hooks import (
    BUILD_ROOTS_KEY,
    PHASE_BUILD_ROOTS_RESOLVED,
    TRACE_NODE_BUILD_ROOTS,
    resolved_build_roots,
)
from autonomous_agent.harness import flow_facts

POM = "<project/>"


def _repository(workspace: Path, name: str) -> None:
    (workspace / name).mkdir(parents=True)
    (workspace / name / "pom.xml").write_text(POM, encoding="utf-8")


def _events(run_dir: Path) -> list[dict[str, Any]]:
    trace = run_dir / "trace.jsonl"
    if not trace.exists():
        return []
    lines = trace.read_text(encoding="utf-8").splitlines()
    return [e for e in map(json.loads, lines) if e.get("node") == TRACE_NODE_BUILD_ROOTS]


def test_one_event_per_resolution_that_changed_the_list(tmp_path: Path) -> None:
    run_dir, workspace = tmp_path / "run", tmp_path / "workspace"
    run_dir.mkdir()
    _repository(workspace, "repo-one")
    ledger: dict[str, Any] = {"run_dir": str(run_dir)}

    assert resolved_build_roots(ledger, workspace) == ["repo-one"]
    first = _events(run_dir)
    assert len(first) == 1
    assert first[0]["phase"] == PHASE_BUILD_ROOTS_RESOLVED
    assert first[0]["roots"] == ["repo-one"] and first[0]["added"] == ["repo-one"]
    assert first[0]["count"] == 1

    # The same tree read again, and a process that cannot read it: the list stands, no event.
    assert resolved_build_roots(ledger, workspace) == ["repo-one"]
    assert resolved_build_roots(ledger, tmp_path / "absent") == ["repo-one"]
    assert len(_events(run_dir)) == 1

    # A repository that appeared changes the list: one more event, naming what was added.
    _repository(workspace, "repo-two")
    assert resolved_build_roots(ledger, workspace) == ["repo-one", "repo-two"]
    second = _events(run_dir)
    assert len(second) == 2
    assert second[1]["roots"] == ["repo-one", "repo-two"] and second[1]["added"] == ["repo-two"]
    assert ledger[BUILD_ROOTS_KEY] == ["repo-one", "repo-two"]


def test_a_ledger_without_a_run_directory_still_resolves(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _repository(workspace, "repo-one")
    ledger: dict[str, Any] = {}
    assert resolved_build_roots(ledger, workspace) == ["repo-one"]
    assert ledger == {BUILD_ROOTS_KEY: ["repo-one"]}


def test_the_dump_lists_the_roots_and_how_many_resolutions() -> None:
    events = [
        {"node": "build_roots", "phase": "resolved", "roots": ["repo-one"], "added": ["repo-one"]},
        {"node": "model", "phase": "call"},
        {
            "node": "build_roots",
            "phase": "resolved",
            "roots": ["repo-one", "repo-two"],
            "added": ["repo-two"],
        },
    ]
    assert flow_facts._build_roots(events) == {
        "resolutions": 2,
        "roots": ["repo-one", "repo-two"],
        "count": 2,
    }


def test_the_dump_says_when_no_resolution_was_recorded() -> None:
    block = flow_facts._build_roots([{"node": "model", "phase": "call"}])
    assert block["resolutions"] == 0
    assert block["roots"] == {"not_applicable": flow_facts.NO_BUILD_ROOTS_EVENT}


def test_the_trace_block_carries_the_key(tmp_path: Path) -> None:
    x_dir = tmp_path / "x"
    x_dir.mkdir()
    event = {"node": "build_roots", "phase": "resolved", "roots": ["repo-one"], "added": []}
    (x_dir / "trace.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    trace = flow_facts._trace(x_dir)
    assert trace is not None
    assert trace["build_roots"] == {"resolutions": 1, "roots": ["repo-one"], "count": 1}
