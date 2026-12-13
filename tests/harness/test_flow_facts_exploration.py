"""`flow_facts` `exploration` — how each arm and each arm-X role looked.

One pure function over `(tool, arguments)` pairs
and shell commands reduces a Claude Code stream (`mcp__lorekeeper__<tool>` blocks, `Bash`) and an arm-X
trace (`tool`/`attempt` events, `sandbox_shell`/`bash`) to one block, so A, B and X are compared on one
definition. Measured, never asserted: two of the counters are heuristics and the block says so.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.flow_facts import (
    EXPLORATION_KEYS,
    exploration_from_calls,
    exploration_from_stream,
    exploration_from_trace,
)
from tests.harness.recorded_runs import measure, sweep, sweep_streams, sweep_traces
from tests.harness.test_flow_facts import synthetic_run

CALLS: list[tuple[str, dict[str, Any]]] = [
    ("list_repositories", {}),
    ("search_spaces", {"query": "where staff see a transfer's history"}),
    ("search_code", {"query": "refund", "space_ids": ["alpha-service@main"], "limit": 20}),
    ("search_code", {"query": "/transfers/{transferId}", "space_ids": ["alpha-service@main"]}),
    (
        "search_code",
        {"query": "OutboundModel", "space_ids": ["alpha-service@main", "beta-ui@main"]},
    ),
    ("search_code", {"query": "transfer_out", "limit": 10}),
    ("search_docs", {"query": "payment return within seven days"}),
    ("get_space_overview", {"space_id": "gamma-events@main"}),
    ("trace_dependencies", {"component_id": "alpha-service@main::x.y#1", "direction": "upstream"}),
    ("trace_dependencies", {"component_id": "alpha-service@main::x.z#2"}),
    ("space_blast_radius", {"space_id": "alpha-service@main", "max_depth": 2}),
    ("blast_radius_of", {"space_ids": ["alpha-service@main"], "direction": "downstream"}),
    ("get_component", {"component_id": "alpha-service@main::x.y#1"}),
]
COMMANDS: list[str] = [
    "ls /home/agent/estate | head -120",
    "ls -1 /home/agent/estate/*.git | wc -l",
    (
        "mkdir -p /workspace/scratch && cd /workspace/scratch && for r in beta-ui gamma-events; do "
        "git clone -q /home/agent/estate/$r.git; done"
    ),
    "cd /workspace/scratch && git clone -q /home/agent/estate/gamma-events.git 2>&1 | tail -1",
    "git clone -q /home/agent/estate/delta-svc.git /workspace/scratch/delta-svc",
    "grep -rn transfer_out /workspace/scratch/beta-ui/src | head",
    "ls /workspace/scratch",
]


def test_exploration_from_calls_counts_listings_clones_spaces_names_and_directions() -> None:
    block = exploration_from_calls(CALLS, COMMANDS)
    assert set(block) == set(EXPLORATION_KEYS)
    # 1 `list_repositories` + 2 `ls` of the estate (the clone commands are not listings).
    assert block["estate_listings"] == 3
    # beta-ui, gamma-events (twice, counted once), delta-svc.
    assert block["clones"] == 3 and block["clone_commands"] == 3
    assert block["spaces"] == ["alpha-service@main", "beta-ui@main", "gamma-events@main"]
    assert block["spaces_searched"] == 3
    # search_spaces + 4 search_code + search_docs.
    assert block["searches"] == 6
    assert block["name_search_queries"] == [
        "/transfers/{transferId}",
        "OutboundModel",
        "transfer_out",
    ]
    assert block["name_searches"] == 3
    assert block["directions"] == {"upstream": 1, "default": 2, "downstream": 1}
    assert block["lorekeeper_calls_by_tool"] == {
        "list_repositories": 1,
        "search_spaces": 1,
        "search_code": 4,
        "search_docs": 1,
        "get_space_overview": 1,
        "trace_dependencies": 2,
        "space_blast_radius": 1,
        "blast_radius_of": 1,
        "get_component": 1,
    }
    assert "heuristic" in block["heuristic"].lower() or "identifier" in block["heuristic"]


def test_name_search_heuristic_keeps_identifiers_and_drops_plain_words() -> None:
    def names(*queries: str) -> list[str]:
        calls = [("search_code", {"query": q}) for q in queries]
        return list(exploration_from_calls(calls, [])["name_search_queries"])

    assert names("refund", "reversal return payment", "requirements template") == []
    assert names(
        "transferUI_out", "putTransfersNotification", "route:POST:/transactionRequests"
    ) == [
        "transferUI_out",
        "putTransfersNotification",
        "route:POST:/transactionRequests",
    ]
    assert names("TRANSFER_PREPARED", "a.b", "ab") == ["TRANSFER_PREPARED", "a.b"]


def _stream(path: Path) -> None:
    def use(tool_id: str, name: str, inp: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": inp}],
            },
            "timestamp": "2026-11-06T09:30:00.000Z",
        }

    rows = [
        {"type": "system", "subtype": "init", "tools": [], "mcp_servers": []},
        use("t1", "mcp__lorekeeper__list_repositories", {}),
        use("t2", "mcp__lorekeeper__search_spaces", {"query": "staff history"}),
        use(
            "t3",
            "mcp__lorekeeper__search_code",
            {"query": "transfer_out", "space_ids": ["b@m", "c@m"]},
        ),
        use(
            "t4",
            "mcp__lorekeeper__trace_dependencies",
            {"component_id": "b@m::x#1", "direction": "upstream"},
        ),
        use("t5", "Bash", {"command": "ls /home/agent/estate"}),
        use(
            "t6",
            "Bash",
            {"command": "cd /workspace/scratch && git clone -q /home/agent/estate/c.git"},
        ),
        use("t7", "Edit", {"file_path": "x", "old_string": "a", "new_string": "b"}),
        {"type": "result", "subtype": "success", "total_cost_usd": 1.0},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_arms_carry_exploration_from_their_stream(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    _stream(run / "stream-b-1.jsonl")
    block = exploration_from_stream(run / "stream-b-1.jsonl")
    assert block is not None
    assert block["estate_listings"] == 2 and block["clones"] == 1
    assert block["spaces"] == ["b@m", "c@m"] and block["name_searches"] == 1
    assert block["directions"] == {"upstream": 1}
    assert block["lorekeeper_calls_by_tool"]["search_code"] == 1
    facts = flow_facts.collect(run)
    assert facts["arms"]["b"]["exploration"] == block
    # The synthetic arm A has a Bash + Edit stream and no Lorekeeper call: a block of zeros, not None.
    a = facts["arms"]["a"]["exploration"]
    assert a["lorekeeper_calls_by_tool"] == {} and a["clones"] == 0
    # An arm with a trial row and no stream (x) reads its block off its whole trace.
    x_trace = run / facts["run"]["x_dir"] / "trace.jsonl"
    assert facts["arms"]["x"]["exploration"] == flow_facts.exploration_of_whole_trace(x_trace)


def test_x_carries_exploration_per_role_from_the_trace(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    x = run / "aa-runs" / "demo-task-x-1"
    events = [
        {
            "node": "tool",
            "phase": "attempt",
            "role": "business",
            "seq": 1,
            "tool": "list_repositories",
            "args": {},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "business",
            "seq": 2,
            "tool": "search_spaces",
            "args": {"query": "staff"},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "business",
            "seq": 3,
            "tool": "blast_radius_of",
            "args": {"space_ids": ["a@m"]},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "architect_design[research-1.1]",
            "seq": 1,
            "tool": "search_code",
            "args": {"query": "TransferPrepared", "space_ids": ["a@m", "b@m"]},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "architect_design[research-1.1]",
            "seq": 2,
            "tool": "blast_radius_of",
            "args": {"space_ids": ["a@m"], "direction": "downstream"},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer[S-1]",
            "seq": 1,
            "tool": "sandbox_shell",
            "args": {"command": "cd /workspace/scratch && git clone -q /home/agent/estate/b.git"},
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer[S-1]",
            "seq": 2,
            "tool": "sandbox_shell",
            "args": {"command": "ls /home/agent/estate"},
        },
        {
            "node": "tool",
            "phase": "result",
            "role": "developer[S-1]",
            "seq": 2,
            "tool": "sandbox_shell",
            "ok": True,
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer[S-1]",
            "seq": 3,
            "tool": "bash",
            "args": {"command": "ls scratch"},
        },
    ]
    with (x / "trace.jsonl").open("a", encoding="utf-8") as fh:
        for e in events:
            fh.write(json.dumps(e) + "\n")
    by_role = exploration_from_trace(x / "trace.jsonl")
    assert by_role is not None
    assert by_role["business"]["estate_listings"] == 1
    assert by_role["business"]["directions"] == {"default": 1}
    research = by_role["architect_design[research-1.1]"]
    assert research["spaces"] == ["a@m", "b@m"] and research["name_searches"] == 1
    assert research["directions"] == {"downstream": 1}
    child = by_role["developer[S-1]"]
    assert child["clones"] == 1 and child["estate_listings"] == 1
    facts = flow_facts.collect(run)
    assert facts["x"]["exploration"] == by_role
    # Every role with a tool attempt has a block, the synthetic child among them.
    assert "developer[S-1]" in facts["x"]["exploration"]


def test_exploration_is_absent_not_raised_without_a_stream_or_trace(tmp_path: Path) -> None:
    assert exploration_from_stream(tmp_path / "missing.jsonl") is None
    assert exploration_from_trace(tmp_path / "missing.jsonl") is None
    run = synthetic_run(tmp_path)
    (run / "aa-runs" / "demo-task-x-1" / "trace.jsonl").unlink()
    facts = flow_facts.collect(run)
    assert facts["x"]["exploration"] is None


# --- the corpus ----------------------------------------------------------------------------------


@sweep("traces", "streams")
def test_recorded_streams_and_traces_reduce_to_an_exploration_block() -> None:
    """Every recorded stream and trace on this checkout reduces to one `exploration` block — measured,
    never asserted beyond non-vacuity: a floor would turn the recorded runs red."""
    streams = sweep_streams()
    traces = sweep_traces()
    arm_blocks = [b for b in (exploration_from_stream(s.path) for s in streams) if b is not None]
    role_blocks: list[dict[str, Any]] = []
    for trace in traces:
        by_role = exploration_from_trace(trace.path)
        if by_role:
            role_blocks.extend(by_role.values())
    for block in [*arm_blocks, *role_blocks]:
        assert set(block) == set(EXPLORATION_KEYS)
    note = measure(
        "exploration",
        streams=len(arm_blocks),
        arms_with_a_name_search=sum(1 for b in arm_blocks if b["name_searches"]),
        arms_searching_more_than_one_space=sum(1 for b in arm_blocks if b["spaces_searched"] > 1),
        arms_cloning=sum(1 for b in arm_blocks if b["clones"]),
        roles=len(role_blocks),
        roles_asking_downstream=sum(1 for b in role_blocks if b["directions"].get("downstream")),
    )
    assert arm_blocks or role_blocks, note
