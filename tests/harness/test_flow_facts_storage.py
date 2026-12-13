"""`flow_facts.x.storage` — the storage facts of a local-first AgentCore run.

The three `efs` events (`materialised` and `published` in each session's `agents/<id>/trace.jsonl`,
`landed` in the orchestrator's `trace.jsonl`), the `efs` Guardrail refusals and run-meta's
`storage_policy` / `storage_reason` / `local_work` are read into one `x.storage` document; a run
with none of them has no `storage` key and the rest of its dump is unaffected. The third test reads
the architecture and the gotchas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import X_DIR, synthetic_run

ROOT = Path(__file__).resolve().parents[2]


def _append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _local_first_run(tmp_path: Path) -> Path:
    run = synthetic_run(tmp_path)
    x = run / "aa-runs" / X_DIR
    meta_path = run / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["storage_policy"] = "local-first"
    meta["storage_reason"] = None
    meta["local_work"] = {
        "path": "/home/agent/.cache/aa-work",
        "fstype": "overlay",
        "free_bytes": 7_400_000_000,
        "total_bytes": 10_000_000_000,
        "reason": "first candidate with 2 GiB free",
    }
    meta["worktrees"] = {"x": "/home/agent/.cache/aa-work/benchmark-demo/wt-x-1"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    materialised_s1 = {
        "node": "efs",
        "phase": "materialised",
        "role": "developer[S-1]",
        "origin": {"source": "/mnt/aa/corpora/train-ticket", "pin": "313886e9"},
        "path": "/home/agent/.cache/aa-work/run/child-S-1-1",
        "base": "abc123",
        "files": 4_812,
        "seconds": 6.4,
        "patches": [{"path": "/mnt/aa/runs/r/origin-x-1.patch", "applied": True, "error": None}],
        "work_root": {"path": "/home/agent/.cache/aa-work", "fstype": "overlay"},
    }
    published_s1 = {
        "node": "efs",
        "phase": "published",
        "role": "developer[S-1]",
        "how": "patch",
        "destination": "/mnt/aa/runs/r/aa-runs/demo-task-x-1/agents/child-S-1-1/story.patch",
        "files": 3,
        "bytes": 2_048,
        "seconds": 0.3,
        "removed": True,
    }
    # The child's own trace, and the dispatcher's tailed copy of the same two events in the run's
    # trace (`container` + `run_seq`, as `ContainerDispatcher` writes them): counted once.
    _append_jsonl(x / "agents" / "child-S-1-1" / "trace.jsonl", [materialised_s1, published_s1])
    _append_jsonl(
        x / "trace.jsonl",
        [
            {**materialised_s1, "container": f"aa-{X_DIR}-child-S-1-1", "run_seq": 1},
            {**published_s1, "container": f"aa-{X_DIR}-child-S-1-1", "run_seq": 2},
            {
                "node": "efs",
                "phase": "landed",
                "role": "developer[S-1]",
                "story": "S-1",
                "patch": "/mnt/aa/runs/r/aa-runs/demo-task-x-1/agents/child-S-1-1/story.patch",
                "applied": True,
                "files": 3,
            },
            {
                "node": "efs",
                "phase": "landed",
                "role": "developer[S-2]",
                "story": "S-2",
                "patch": "/mnt/aa/runs/r/aa-runs/demo-task-x-1/agents/child-S-2-1/story.patch",
                "applied": False,
                "error": "error: patch failed: ts-contacts-service/src/Main.java:12",
            },
        ],
    )
    _append_jsonl(
        x / "agents" / "preflight-developer-preflight-1" / "trace.jsonl",
        [
            {
                "node": "efs",
                "phase": "published",
                "role": "developer[test_preflight]",
                "how": "discarded",
                "destination": "test preflight publishes nothing",
                "files": 0,
                "bytes": 0,
                "seconds": 0.0,
                "removed": True,
            },
            {
                "node": "guardrail",
                "phase": "refused",
                "role": "developer[test_preflight]",
                "tool": "sandbox_shell",
                "command": "cp -r target /mnt/aa/runs/r/wt-x-1/target",
                "rule": "efs",
                "count": 1,
                "of": 3,
                "hard": False,
            },
            {
                "node": "guardrail",
                "phase": "refused",
                "role": "developer[test_preflight]",
                "tool": "sandbox_shell",
                "command": "mvn install",
                "rule": "install",
                "count": 2,
                "of": 3,
                "hard": False,
            },
        ],
    )
    return run


def test_x_storage_reads_the_events_and_run_meta(tmp_path: Path) -> None:
    """`x.storage` carries the policy, its reason and the local work root from run-meta, one entry
    per `efs` event across the run's trace and every `agents/*/trace.jsonl` (a tailed copy counted once),
    and the `efs` refusal count — `install` refusals are not `efs` ones."""
    run = _local_first_run(tmp_path)
    facts = flow_facts.collect(run)
    json.dumps(facts, default=str)
    storage = facts["x"]["storage"]

    assert storage["policy"] == "local-first"
    assert storage["reason"] is None
    assert storage["local_work"]["path"] == "/home/agent/.cache/aa-work"
    assert storage["local_work"]["fstype"] == "overlay"

    assert len(storage["materialised"]) == 1
    materialised = storage["materialised"][0]
    assert materialised["role"] == "developer[S-1]"
    assert materialised["agent"] == "child-S-1-1"
    assert materialised["files"] == 4_812
    assert materialised["seconds"] == 6.4
    assert materialised["patches"] == 1
    assert materialised["patches_failed"] == 0

    published = sorted(storage["published"], key=lambda e: str(e["role"]))
    assert [e["how"] for e in published] == ["patch", "discarded"]
    assert published[0]["agent"] == "child-S-1-1"
    assert published[0]["bytes"] == 2_048
    assert published[0]["files"] == 3
    assert published[1]["agent"] == "preflight-developer-preflight-1"
    assert published[1]["bytes"] == 0

    landed = storage["landed"]
    assert [(e["story"], e["applied"]) for e in landed] == [("S-1", True), ("S-2", False)]
    assert landed[0]["files"] == 3 and landed[0]["error"] is None
    assert landed[1]["error"].startswith("error: patch failed")
    assert landed[1]["agent"] is None  # the orchestrator's own event, not a session's

    assert storage["efs_refusals"] == 1
    # Every entry carries the same keys, whatever the phase (the FLOW's per-session table).
    for entry in [*storage["materialised"], *storage["published"], *landed]:
        assert {
            "agent",
            "role",
            "story",
            "files",
            "bytes",
            "seconds",
            "applied",
            "how",
            "error",
        } <= set(entry)


def test_an_older_run_has_no_storage_key_and_renders_as_before(tmp_path: Path) -> None:
    """A run with no `storage_policy` and no `efs` event has no `x.storage` key, and
    the rest of the dump is unchanged — the recorded shapes the module's other tests pin."""
    run = synthetic_run(tmp_path)
    facts = flow_facts.collect(run)
    assert "storage" not in facts["x"]
    assert facts["meta"]["task"] == "demo-task"
    assert facts["x"]["trace"] is not None
    # `storage_policy: mounted` alone (a docker run) is enough to render the key,
    # with empty lists and `local_work` None.
    meta_path = run / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["storage_policy"] = "mounted"
    meta["storage_reason"] = "docker backend"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    storage = flow_facts.collect(run)["x"]["storage"]
    assert storage["policy"] == "mounted"
    assert storage["reason"] == "docker backend"
    assert storage["local_work"] is None
    assert storage["materialised"] == [] and storage["published"] == [] and storage["landed"] == []
    assert storage["efs_refusals"] == 0


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _section(text: str, heading: str, next_heading: str) -> str:
    start = text.index(heading)
    end = text.index(next_heading, start)
    return text[start:end]


def test_the_runbook_and_docs_name_the_storage_facts() -> None:
    """The documentation: `local_tree` in the architecture's module table, the AgentCore section's
    work root and publish event, the gotchas entry."""
    architecture = _read("docs/architecture.md")
    module_map = architecture[architecture.index("## Module map") :]
    assert "`local_tree`" in module_map, "the module table does not name local_tree.py"
    agentcore = _section(architecture, "## AgentCore backend", "## One Developer role")
    assert "AA_LOCAL_WORK_ROOT" in agentcore and "efs/published" in agentcore

    gotchas = _read("docs/gotchas.md")
    assert "AA_LOCAL_WORK_ROOT" in gotchas and "2.3 ms" in gotchas
    assert "local-first" in gotchas
