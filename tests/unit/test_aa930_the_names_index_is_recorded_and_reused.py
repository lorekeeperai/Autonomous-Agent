"""The names index is recorded and reused.

`names_index.hand_over` writes one `names_index` event (`written` with `bytes`, `surfaces`,
`words`, `build_s`, `reused`; `skipped` with the `reason`) and keeps the index in the run
directory under the state of the workspace it was built from, so a second launch of the same run
on an unchanged workspace copies it. And every design says where its finished sketch is kept:
the stage's own file (`stage_keep/<role>/sketch.json`), not a second copy.
"""

from __future__ import annotations

import gzip
import inspect
import json
import os
from pathlib import Path
from typing import Any

from autonomous_agent import dispatcher
from autonomous_agent.agent_protocol import INPUT_DIR, AgentSpec
from autonomous_agent.grounding import names_index
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import scope_round_files, segments, stage_keep
from tests.unit.test_scope_reads_writes import _story, design

DESIGN_ROLE = AgentSpec(kind="role", role="architect_design", label="architect_design")


def _workspace(root: Path) -> Path:
    (root / ".git").mkdir(parents=True)
    source = root / "ledger-service" / "src"
    source.mkdir(parents=True)
    (source / "Settle.java").write_text("class SettleRequest { int window; }\n", encoding="utf-8")
    (root / "mail-service").mkdir()
    (root / "mail-service" / "Sender.java").write_text("class Sender {}\n", encoding="utf-8")
    return root


def _host(tmp_path: Path, workspace: Path | None) -> dict[str, Any]:
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    return {"run_dir": str(run_dir), "workspace": str(workspace) if workspace else ""}


def _events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("node") == names_index.NAMES_INDEX_NODE]


def _held(agent_dir: Path) -> dict[str, Any]:
    data = (agent_dir / INPUT_DIR / names_index.NAMES_INDEX_FILE).read_bytes()
    return dict(json.loads(gzip.decompress(data)))


def test_the_host_records_the_index_it_wrote(tmp_path: Path) -> None:
    ledger = _host(tmp_path, _workspace(tmp_path / "ws"))
    agent_dir = tmp_path / "run" / "agents" / "role-architect_design-1"
    event = names_index.hand_over(agent_dir, DESIGN_ROLE, ledger, run_dir=tmp_path / "run")
    assert event is not None and event["phase"] == names_index.PHASE_WRITTEN
    assert event["role"] == "architect_design" and event["reused"] is False
    assert event["surfaces"] == 2 and event["words"] > 0 and event["build_s"] >= 0
    target = agent_dir / INPUT_DIR / names_index.NAMES_INDEX_FILE
    assert event["bytes"] == target.stat().st_size
    (recorded,) = _events(ledger)
    assert {k: recorded[k] for k in event} == event


def test_no_index_is_one_skipped_event_with_its_reason(tmp_path: Path) -> None:
    ledger = _host(tmp_path, tmp_path / "nowhere")
    agent_dir = tmp_path / "run" / "agents" / "role-architect_design-1"
    event = names_index.hand_over(agent_dir, DESIGN_ROLE, ledger, run_dir=tmp_path / "run")
    assert event is not None and event["phase"] == names_index.PHASE_SKIPPED
    assert event["reason"] == names_index.WHY_NO_WORKSPACE
    assert "bytes" not in event and len(_events(ledger)) == 1
    assert not (agent_dir / INPUT_DIR / names_index.NAMES_INDEX_FILE).exists()


def test_an_index_over_the_bound_is_skipped_and_not_kept(tmp_path: Path, monkeypatch: Any) -> None:
    ledger = _host(tmp_path, _workspace(tmp_path / "ws"))
    monkeypatch.setattr(names_index, "NAMES_INDEX_MAX_BYTES", 10)
    event = names_index.hand_over(tmp_path / "a", DESIGN_ROLE, ledger, run_dir=tmp_path / "run")
    assert event is not None and event["phase"] == names_index.PHASE_SKIPPED
    assert event["reason"] == names_index.WHY_OVER_BOUND
    assert not list((tmp_path / "run").glob(f"{names_index.KEPT_SUBDIR}/*"))


def test_any_other_agent_gets_no_index_and_no_event(tmp_path: Path) -> None:
    ledger = _host(tmp_path, _workspace(tmp_path / "ws"))
    for spec in (
        AgentSpec(kind="researcher", role="architect_design", label="r", job=1),
        AgentSpec(kind="child", role="developer", label="c", story="S1"),
        AgentSpec(kind="role", role="business", label="business"),
    ):
        target = tmp_path / spec.kind / spec.role
        assert names_index.hand_over(target, spec, ledger, run_dir=tmp_path / "run") is None
        assert not target.exists()
    assert _events(ledger) == []
    assert not (tmp_path / "run" / names_index.KEPT_SUBDIR).exists()


def test_a_second_launch_on_an_unchanged_workspace_copies_the_index(
    tmp_path: Path, monkeypatch: Any
) -> None:
    ledger = _host(tmp_path, _workspace(tmp_path / "ws"))
    run_dir = tmp_path / "run"
    first_dir = run_dir / "agents" / "role-architect_design-1"
    second_dir = run_dir / "agents" / "role-architect_design-2"
    first = names_index.hand_over(first_dir, DESIGN_ROLE, ledger, run_dir=run_dir)
    assert first is not None and first["reused"] is False
    builds: list[str] = []
    real = names_index.build
    monkeypatch.setattr(names_index, "build", lambda w: builds.append(str(w)) or real(w))
    second = names_index.hand_over(second_dir, DESIGN_ROLE, ledger, run_dir=run_dir)
    assert second is not None and second["phase"] == names_index.PHASE_WRITTEN
    assert second["reused"] is True and builds == []
    assert second["state"] == first["state"]
    for key in ("bytes", "surfaces", "words"):
        assert second[key] == first[key]
    assert _held(second_dir) == _held(first_dir)
    assert names_index.read({"run_dir": str(second_dir)}) is not None
    assert [e["reused"] for e in _events(ledger)] == [False, True]


def test_a_changed_workspace_is_indexed_again(tmp_path: Path) -> None:
    root = _workspace(tmp_path / "ws")
    ledger = _host(tmp_path, root)
    run_dir = tmp_path / "run"
    first = names_index.hand_over(run_dir / "a1", DESIGN_ROLE, ledger, run_dir=run_dir)
    # A file rewritten at the same size, a new file, a new top-level directory: each is a new state.
    states = [names_index.workspace_state(str(root))]
    target = root / "ledger-service" / "src" / "Settle.java"
    target.write_text("class RefundRequest { int window; }\n", encoding="utf-8")
    os.utime(target, ns=(1, target.stat().st_mtime_ns + 1_000_000))
    states.append(names_index.workspace_state(str(root)))
    (root / "mail-service" / "Reader.java").write_text("class Reader {}\n", encoding="utf-8")
    states.append(names_index.workspace_state(str(root)))
    (root / "audit-service").mkdir()
    states.append(names_index.workspace_state(str(root)))
    assert None not in states and len(set(states)) == 4
    second = names_index.hand_over(run_dir / "a2", DESIGN_ROLE, ledger, run_dir=run_dir)
    assert first is not None and second is not None
    assert second["reused"] is False and second["state"] != first["state"]
    tree = names_index.IndexedTree(_held(run_dir / "a2"))
    assert tree.found("ledger-service", ["RefundRequest", "SettleRequest"]) == {"RefundRequest"}


def test_a_kept_index_this_cannot_read_is_built_again(tmp_path: Path) -> None:
    ledger = _host(tmp_path, _workspace(tmp_path / "ws"))
    run_dir = tmp_path / "run"
    names_index.hand_over(run_dir / "a1", DESIGN_ROLE, ledger, run_dir=run_dir)
    (kept,) = (run_dir / names_index.KEPT_SUBDIR).glob("*.json.gz")
    kept.write_bytes(b"not an index")
    event = names_index.hand_over(run_dir / "a2", DESIGN_ROLE, ledger, run_dir=run_dir)
    assert event is not None and event["reused"] is False
    assert names_index.read({"run_dir": str(run_dir / "a2")}) is not None
    # Without a run directory nothing is kept and the index is written.
    event = names_index.hand_over(run_dir / "a3", DESIGN_ROLE, ledger, run_dir=None)
    assert event is not None and event["phase"] == names_index.PHASE_WRITTEN
    assert event["reused"] is False


def test_the_state_is_none_without_a_workspace(tmp_path: Path) -> None:
    assert names_index.workspace_state(None) is None
    assert names_index.workspace_state(str(tmp_path / "nowhere")) is None


def test_both_dispatchers_hand_the_index_over_with_their_run_directory() -> None:
    call = "names_index.hand_over(agent_dir, spec, self.ledger, run_dir=self.run_dir)"
    assert call in inspect.getsource(dispatcher)
    hosted = Path(dispatcher.__file__).parents[1] / "extensions" / "agentcore" / "dispatcher.py"
    assert call in hosted.read_text(encoding="utf-8")


def test_every_design_says_where_its_finished_sketch_is_kept(tmp_path: Path) -> None:
    ledger: dict[str, Any] = {"run_dir": str(tmp_path)}
    sketch = design(_story("S1", writes=["ledger-service/src/"]))
    # No scope round, no follow-up: the stage's own file is the record.
    stage_keep.keep_sketch(ledger, "architect_design", sketch)  # type: ignore[arg-type]
    record = scope_round_files.record_final(ledger, "architect_design")
    assert record is not None
    assert record["file"] == "stage_keep/architect_design/sketch.json"
    assert record["bytes"] == (tmp_path / record["file"]).stat().st_size
    assert record["scope_rounds"] == []
    assert json.loads((tmp_path / record["file"]).read_text(encoding="utf-8"))["stories"]
    assert not (tmp_path / scope_round_files.ROUNDS_SUBDIR).exists()  # no second copy
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == scope_round_files.FINAL_PHASE]
    assert event["node"] == "architect_design" and event["file"] == record["file"]
    # With rounds, the record names their files beside it.
    scope_round_files.keep(ledger, 1, sketch, sketch)
    record = scope_round_files.record_final(ledger, "architect_design")
    assert record is not None
    assert record["scope_rounds"] == ["round-1-after.json", "round-1-before.json"]


def test_a_sketch_that_was_not_kept_is_said_and_other_stages_say_nothing(tmp_path: Path) -> None:
    ledger: dict[str, Any] = {"run_dir": str(tmp_path)}
    record = scope_round_files.record_final(ledger, "architect_design")
    assert record is not None and record["file"] is None and record["reason"]
    assert scope_round_files.record_final(ledger, "developer") is None
    assert scope_round_files.record_final(None, "architect_design") is None
    assert scope_round_files.record_final({}, "architect_design") is None
    # The design stage records it where it keeps the sketch.
    source = inspect.getsource(segments)
    kept = source.index("stage_keep.keep_sketch(ledger, segments.role, sketch)")
    assert "record_final_sketch(ledger, segments.role)" in source[kept : kept + 200]
