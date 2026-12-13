"""`autonomous_agent.harness.flow_facts` reads the AgentCore record.

An AgentCore run writes `launches.jsonl` (one `launched` and one `exited` row per session, with
`session_id` and `runtime_arn`) where a docker run writes `containers.jsonl`; its arm-X tree lives on
the orchestrator's local disk, so no `wt-x-1` sits under the run directory. `x.containers` folds
whichever file exists and says which (`source`), `x.surefire` states why no span was read, and
`x.storage` counts the dispatcher's tailed copy of a session event once by `(phase, role, path)`
rather than by every field. The four `launches.jsonl` rows are literals copied from a recorded
train-ticket-2-card-shortfall run; the re-render test reads that run's local record through
`pinned_run` and skips when it is absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.harness.recorded_runs import pinned_run
from tests.harness.test_flow_facts import X_DIR, synthetic_run
from tests.unit.dump_keys import named

PINNED = "benchmark-train-ticket-2-card-shortfall-05112026T1641"
#: Every session of the pinned run: 1 preflight + 3 roles (business, architect, developer's
#: integration pass) + 11 researchers + 2 children.
PINNED_SESSIONS = 17

PREFLIGHT = "train-ti-preflight-developer-preflight-1-49d19b8ffcdd4df583c83d545f2e6943"
BUSINESS = "train-ti-role-business-1-a79c4819717f4fd188c79f1f54e2ab3d"
DEVELOPER_ARN = "arn:aws:bedrock-agentcore:us-east-1:141145164275:runtime/aa_developer-zbs9Q6AhJG"
BUSINESS_ARN = "arn:aws:bedrock-agentcore:us-east-1:141145164275:runtime/aa_business-u3dWCN2RlJ"

LAUNCHES: list[dict[str, Any]] = [
    {
        "name": PREFLIGHT,
        "kind": "preflight",
        "role": "developer",
        "label": "developer[test_preflight]",
        "story": None,
        "job": None,
        "attempt": 1,
        "image": "aa-agentcore-developer",
        "status": "launched",
        "exit_code": None,
        "elapsed_s": 0.0,
        "at": 1793897348.5503407,
        "backend": "agentcore",
        "session_id": PREFLIGHT,
        "runtime_arn": DEVELOPER_ARN,
    },
    {
        "name": BUSINESS,
        "kind": "role",
        "role": "business",
        "label": "business",
        "story": None,
        "job": None,
        "attempt": 1,
        "image": "aa-agentcore-business",
        "status": "launched",
        "exit_code": None,
        "elapsed_s": 0.0,
        "at": 1793897348.672373,
        "backend": "agentcore",
        "session_id": BUSINESS,
        "runtime_arn": BUSINESS_ARN,
    },
    {
        "name": BUSINESS,
        "kind": "role",
        "role": "business",
        "label": "business",
        "story": None,
        "job": None,
        "attempt": 1,
        "image": "aa-agentcore-business",
        "status": "exited",
        "exit_code": 0,
        "elapsed_s": 457.7,
        "at": 1793897806.4222827,
        "backend": "agentcore",
        "session_id": BUSINESS,
        "runtime_arn": BUSINESS_ARN,
        "stderr_tail": "",
    },
    {
        "name": PREFLIGHT,
        "kind": "preflight",
        "role": "developer",
        "label": "developer[test_preflight]",
        "story": None,
        "job": None,
        "attempt": 1,
        "image": "aa-agentcore-developer",
        "status": "exited",
        "exit_code": 0,
        "elapsed_s": 790.1,
        "at": 1793898138.6795084,
        "backend": "agentcore",
        "session_id": PREFLIGHT,
        "runtime_arn": DEVELOPER_ARN,
        "stderr_tail": "",
    },
]

#: The folded shape `flow_gantt` reads, whichever file is the source.
CONTAINER_KEYS = {
    "name",
    "label",
    "kind",
    "role",
    "story",
    "job",
    "attempt",
    "image",
    "launched",
    "launched_epoch",
    "exited",
    "exited_epoch",
    "elapsed_s",
    "exit_code",
    "stderr_tail",
}


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _local_first_meta(run: Path) -> None:
    meta_path = run / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["storage_policy"] = "local-first"
    meta["storage_reason"] = None
    meta["local_work"] = {"path": "/home/agent/.cache/aa-work", "fstype": "overlay"}
    meta["worktrees"] = {"x": "/home/agent/.cache/aa-work/benchmark-demo/wt-x-1"}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def _agentcore_run(tmp_path: Path) -> Path:
    """The synthetic run as an AgentCore local-first one: `launches.jsonl` instead of
    `containers.jsonl`, no `wt-x-1` under the run directory."""
    import shutil

    run = synthetic_run(tmp_path)
    x = run / "aa-runs" / X_DIR
    (x / "containers.jsonl").unlink()
    _jsonl(x / "launches.jsonl", LAUNCHES)
    shutil.rmtree(run / "wt-x-1")
    _local_first_meta(run)
    return run


def test_containers_fold_launches_jsonl_when_containers_jsonl_is_absent(tmp_path: Path) -> None:
    """Without `containers.jsonl`, `x.containers` is `launches.jsonl` folded the same way — one
    entry per session keyed by its name, the docker record's keys plus `session_id`, `runtime_arn` and
    `source: "launches.jsonl"`; a docker run's entries say `source: "containers.jsonl"`."""
    run = _agentcore_run(tmp_path)
    facts = flow_facts.collect(run)
    json.dumps(facts, default=str)
    containers = facts["x"]["containers"]

    assert set(containers) == {PREFLIGHT, BUSINESS}
    for entry in containers.values():
        assert CONTAINER_KEYS | {"session_id", "runtime_arn", "source"} <= set(entry)
        assert entry["source"] == "launches.jsonl"
    business = containers[BUSINESS]
    assert business["session_id"] == BUSINESS
    assert business["runtime_arn"] == BUSINESS_ARN
    assert business["kind"] == "role" and business["role"] == "business"
    assert business["launched"] == "2026-11-05T16:49:08.672373+00:00"
    assert business["launched_epoch"] == 1793897348.672373
    assert business["exited"] == "2026-11-05T16:56:46.422283+00:00"
    assert business["elapsed_s"] == 457.7
    assert business["exit_code"] == 0
    assert business["stderr_tail"] == ""
    preflight = containers[PREFLIGHT]
    assert preflight["label"] == "developer[test_preflight]"
    assert preflight["runtime_arn"] == DEVELOPER_ARN
    assert preflight["elapsed_s"] == 790.1

    # The docker record keeps its shape, with the source named; `containers.jsonl` wins when both
    # files exist.
    docker = synthetic_run(tmp_path / "docker")
    docker_x = docker / "aa-runs" / X_DIR
    _jsonl(docker_x / "launches.jsonl", LAUNCHES)
    docker_containers = flow_facts.collect(docker)["x"]["containers"]
    assert "child-S-1-1" in docker_containers and BUSINESS not in docker_containers
    for entry in docker_containers.values():
        assert entry["source"] == "containers.jsonl"
        assert entry["session_id"] is None and entry["runtime_arn"] is None

    # Neither file: None.
    assert flow_facts._containers(tmp_path / "nowhere") is None


def test_surefire_states_a_reason_when_no_tree_is_under_the_run_dir(tmp_path: Path) -> None:
    """A local-first run keeps its arm-X tree on the orchestrator's disk, so `x.surefire` says
    why no span was read instead of being an empty record; a run with `wt-x-1` carries its spans
    plus `reason: None`; a docker run without the tree is `None`."""
    run = _agentcore_run(tmp_path)
    surefire = flow_facts.collect(run)["x"]["surefire"]
    want = {
        "reason": "no wt-x-1 under the run directory (local-first tree)",
        "pre_gate": None,
        "gate": None,
    }
    assert named(surefire, want) == want

    with_tree = synthetic_run(tmp_path / "docker")
    surefire = flow_facts.collect(with_tree)["x"]["surefire"]
    assert surefire["reason"] is None
    assert surefire["pre_gate"]["reports"] > 0
    assert surefire["gate"] is None

    # A docker (mounted) run whose tree is gone is `None`: no reason to state.
    import shutil

    shutil.rmtree(with_tree / "wt-x-1")
    assert flow_facts.collect(with_tree)["x"]["surefire"] is None


def test_storage_dedupes_a_tailed_copy_by_phase_role_and_path(tmp_path: Path) -> None:
    """The dispatcher's tailed copy of a session's `efs` event may differ from the session's own
    record in a field (`bytes` written later, `maven_config`, rounding); the dedupe key is
    `(phase, role, path | destination | patch)`, so the copy is one entry — and `bytes` /
    `maven_config` are carried on the entry."""
    run = _agentcore_run(tmp_path)
    x = run / "aa-runs" / X_DIR
    materialised = {
        "node": "efs",
        "phase": "materialised",
        "role": "developer[S-1]",
        "path": "/home/agent/.cache/aa-work/run/child-S-1-1",
        "files": 4_812,
        "seconds": 6.4,
        "patches": [],
    }
    published = {
        "node": "efs",
        "phase": "published",
        "role": "developer[S-1]",
        "how": "patch",
        "destination": "/mnt/aa/runs/r/aa-runs/demo-task-x-1/agents/child-S-1-1/story.patch",
        "files": 3,
        "seconds": 0.3,
    }
    _jsonl(x / "agents" / "child-S-1-1" / "trace.jsonl", [materialised, published])
    _jsonl(
        x / "trace.jsonl",
        [
            # The tailed copies carry fields the session's own record lacks.
            {
                **materialised,
                "bytes": 91_234_567,
                "maven_config": {"written": True, "modules": 3},
                "container": f"aa-{X_DIR}-child-S-1-1",
                "run_seq": 1,
            },
            {**published, "bytes": 2_048, "container": f"aa-{X_DIR}-child-S-1-1", "run_seq": 2},
            # Two distinct events of the same phase and role: two entries.
            {
                "node": "efs",
                "phase": "landed",
                "role": "developer[S-1]",
                "story": "S-1",
                "patch": "/mnt/aa/runs/r/agents/child-S-1-1/story.patch",
                "applied": True,
            },
            {
                "node": "efs",
                "phase": "landed",
                "role": "developer[S-1]",
                "story": "S-1",
                "patch": "/mnt/aa/runs/r/agents/child-S-1-2/story.patch",
                "applied": True,
            },
        ],
    )
    storage = flow_facts.collect(run)["x"]["storage"]
    assert storage["policy"] == "local-first"
    assert len(storage["materialised"]) == 1
    assert len(storage["published"]) == 1
    assert len(storage["landed"]) == 2
    entry = storage["materialised"][0]
    assert entry["agent"] == "child-S-1-1"
    assert entry["bytes"] == 91_234_567
    assert entry["maven_config"] == {"written": True, "modules": 3}
    assert storage["published"][0]["bytes"] == 2_048
    assert storage["landed"][0]["maven_config"] is None
    assert "maven_config" in flow_facts._STORAGE_KEYS and "bytes" in flow_facts._STORAGE_KEYS


def test_rerender_of_the_0511_fixture_has_every_session() -> None:
    """The pinned train-ticket-2-card-shortfall run on AgentCore (local-first): `collect` reads
    every session from `launches.jsonl`, the surefire record states its reason, the storage entries
    are deduplicated. Skips when the run is not in this checkout."""
    run = pinned_run(PINNED)
    run.artifact("aa-runs/train-ticket-2-card-shortfall-x-1/launches.jsonl")
    facts = flow_facts.collect(run.path)
    json.dumps(facts, default=str)
    x = facts["x"]

    containers = x["containers"]
    assert len(containers) == PINNED_SESSIONS
    assert all(c["source"] == "launches.jsonl" for c in containers.values())
    assert all(c["session_id"] and c["runtime_arn"] for c in containers.values())
    assert all(c["launched"] and c["exited"] for c in containers.values())
    assert sorted({c["kind"] for c in containers.values()}) == [
        "child",
        "preflight",
        "researcher",
        "role",
    ]

    assert x["surefire"]["reason"] == "no wt-x-1 under the run directory (local-first tree)"
    assert facts["meta"]["storage_policy"] == "local-first"
    storage = x["storage"]
    assert storage["policy"] == "local-first"
    for phase in ("materialised", "published", "landed"):
        keys = [(e["role"], e.get("agent")) for e in storage[phase]]
        assert len(keys) == len(set(keys)), f"{phase} holds a duplicated entry"
