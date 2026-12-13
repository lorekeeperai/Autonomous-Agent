"""The `efs/materialised` trace event is compact.

`LocalTree.event` carries `members` and `bases` as counts plus `cloned` (the names of the members this
session cloned), not the full `MaterialiseReport` - every corpus member (`{"repo", "dest", "cloned"}`)
and every base sha; `launch.json`'s `materialised` record keeps the full lists. `flow_facts` reads both
the list and the count shapes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from extensions.agentcore import agent_server, constants, local_tree


def _tree(tmp_path: Path, member_count: int = 103) -> agent_server.LocalTree:
    path = tmp_path / "root"
    path.mkdir()
    members = [
        {
            "repo": f"repo-{i:03d}",
            "dest": "start" if i == 0 else f"scratch/repo-{i:03d}",
            "cloned": i in (0, 7),
        }
        for i in range(member_count)
    ]
    report = local_tree.MaterialiseReport(
        path=path,
        base="a" * 40,
        files=12,
        seconds=1.5,
        patches=[{"path": "/mnt/aa/origin.patch", "applied": True, "error": None}],
        bases={"repo-000": "a" * 40, "repo-007": "b" * 40},
        members=members,
    )
    work_root = local_tree.WorkRoot(
        path=tmp_path, fstype="overlay", free_bytes=1, total_bytes=2, reason=""
    )
    return agent_server.LocalTree(path=path, report=report, work_root=work_root)


ORIGIN = local_tree.TreeOrigin(source="/mnt/aa/corpora/mojaloop", pin="c" * 40)


def test_materialised_event_carries_counts_and_cloned_names(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    event = tree.event(label="developer[S-1]", origin=ORIGIN)
    assert event["node"] == constants.EFS_NODE
    assert event["phase"] == constants.PHASE_MATERIALISED
    assert event["members"] == 103
    assert event["bases"] == 2
    assert event["cloned"] == ["repo-000", "repo-007"]
    # Every other field is kept.
    assert event["path"] == str(tree.path)
    assert event["base"] == "a" * 40
    assert event["files"] == 12 and event["seconds"] == 1.5
    assert event["patches"] == [{"path": "/mnt/aa/origin.patch", "applied": True, "error": None}]
    assert event["origin"] == {"source": ORIGIN.source, "pin": ORIGIN.pin}
    assert event["work_root"]["fstype"] == "overlay"
    assert "bytes" in event and "maven_config" in event
    # The launch record keeps the full lists.
    record = tree.record(origin=ORIGIN)
    assert len(record["members"]) == 103
    assert record["bases"] == {"repo-000": "a" * 40, "repo-007": "b" * 40}
    assert "node" not in record and "phase" not in record and "role" not in record
    # A single tree: zero counts, no cloned names.
    single = agent_server.LocalTree(
        path=tree.path,
        report=local_tree.MaterialiseReport(path=tree.path, base="d" * 40, files=1, seconds=0.1),
        work_root=tree.work_root,
    )
    small = single.event(label="developer[S-2]", origin=ORIGIN)
    assert small["members"] == 0 and small["bases"] == 0 and small["cloned"] == []


def _materialised(**fields: Any) -> dict[str, Any]:
    return {
        "node": "efs",
        "phase": "materialised",
        "role": "developer[S-1]",
        "files": 3,
        "patches": [],
        **fields,
    }


def test_flow_facts_reads_old_and_new_shapes(tmp_path: Path) -> None:
    old = _materialised(
        members=[
            {"repo": "alpha", "dest": "alpha", "cloned": True},
            {"repo": "beta", "dest": "scratch/beta", "cloned": False},
            {"repo": "gamma", "dest": "scratch/gamma", "cloned": True},
        ],
        bases={"alpha": "1" * 40, "gamma": "2" * 40},
    )
    new = _materialised(members=3, bases=2, cloned=["alpha", "gamma"])
    for event in (old, new):
        entry = flow_facts._storage_entry(event, "child-S-1-1", tmp_path)
        assert entry["members"] == 3, event
        assert entry["bases"] == 2, event
        assert entry["cloned"] == ["alpha", "gamma"], event
        assert entry["patches"] == 0 and entry["files"] == 3
    # A single-tree event of either shape: zeros, no names; missing keys likewise.
    for event in (_materialised(members=[], bases={}), _materialised(), _materialised(members=0)):
        entry = flow_facts._storage_entry(event, None, tmp_path)
        assert entry["members"] == 0 and entry["bases"] == 0 and entry["cloned"] == []


def test_exit_criteria_efs_materialised_compact(tmp_path: Path) -> None:
    """The event of a 103-member root fits in well under 2 KB and `flow_facts`
    projects it into the same entry the full report would have produced."""
    tree = _tree(tmp_path)
    event = tree.event(label="developer[S-1]", origin=ORIGIN)
    assert len(json.dumps(event)) < 2048, len(json.dumps(event))
    full = {
        "node": constants.EFS_NODE,
        "phase": constants.PHASE_MATERIALISED,
        "role": "developer[S-1]",
        **tree.record(origin=ORIGIN),
    }
    assert len(json.dumps(full)) > 5 * len(json.dumps(event))
    assert flow_facts._storage_entry(event, "a", tmp_path) == flow_facts._storage_entry(
        full, "a", tmp_path
    )
