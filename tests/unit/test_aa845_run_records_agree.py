"""A run directory's records agree.

One run record name holds both worktree path sets and is read everywhere, and a recorded run
that holds a second file for the other set still loads; the dump's `meta` block carries the
launch's free-space figures; the generated stage table has the test-preflight row the dump has,
marked overlapped with its slack; a `Settings` field set through a hosted invocation's `env`
section is labelled as the invocation's in the recorded sources.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import (
    abx_flow,
    abx_harness,
    abx_sections,
    flow_facts,
    restore_worktree,
    run_record,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)
from extensions.agentcore import orchestrator_server
from extensions.agentcore import overrides as overrides_module
from tests.unit.test_aa793_dump_cost_profile import T0, TRACE, _run
from tests.unit.test_aa833_dump_critical_path import _sessions
from tests.unit.test_agentcore_orchestrator import _env

# --- (a) one run record -----------------------------------------------------------------------


def test_one_record_holds_both_path_sets(tmp_path: Path) -> None:
    assert abx_benchmark.RUN_META_NAME == abx_harness.RUN_META_NAME == run_record.RUN_RECORD_NAME
    record = tmp_path / run_record.RUN_RECORD_NAME
    record.write_text(json.dumps({"task": "demo", "worktrees": {"x": "/planned/wt-x-1"}}))

    abx_harness.write_run_meta(tmp_path, {"worktrees_made": {"x": "/used/wt-x-1"}})

    assert not (tmp_path / run_record.LEGACY_RUN_RECORD_NAME).exists(), "one file, one name"
    written = json.loads(record.read_text(encoding="utf-8"))
    assert written == {
        "task": "demo",
        "worktrees": {"x": "/planned/wt-x-1"},
        "worktrees_made": {"x": "/used/wt-x-1"},
    }
    assert run_record.worktrees_of(written) == {"x": "/used/wt-x-1"}
    for read in (
        run_record.read_run_record,
        abx_harness.read_run_meta,
        abx_sections._read_meta,
        restore_worktree.read_run_meta,
    ):
        assert read(tmp_path) == written, read


def test_the_benchmark_writes_the_trials_paths_into_the_record() -> None:
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert 'write_run_meta(run_dir, {"worktrees_made": made})' in source
    assert 'write_run_meta(run_dir, {"worktrees": made})' not in source


def test_a_recorded_run_with_both_files_still_loads_and_is_not_rewritten(tmp_path: Path) -> None:
    record = tmp_path / run_record.RUN_RECORD_NAME
    legacy = tmp_path / run_record.LEGACY_RUN_RECORD_NAME
    record.write_text(json.dumps({"task": "demo", "worktrees": {"a": "/planned/a", "x": "/p/x"}}))
    legacy.write_text(json.dumps({"worktrees": {"x": "/used/x"}, "preflight": {"mcp": "ok"}}))
    before = (record.read_bytes(), legacy.read_bytes())

    read = run_record.read_run_record(tmp_path)

    assert read["worktrees"] == {"a": "/planned/a", "x": "/p/x"}
    assert read["worktrees_made"] == {"x": "/used/x"}
    assert read["preflight"] == {"mcp": "ok"}, "a key only the older file holds"
    assert run_record.worktrees_of(read) == {"a": "/planned/a", "x": "/used/x"}
    assert (record.read_bytes(), legacy.read_bytes()) == before
    meta = flow_facts._meta(tmp_path)
    assert meta is not None and meta["worktrees"] == {"a": "/planned/a", "x": "/p/x"}
    assert meta["worktrees_made"] == {"x": "/used/x"}


def test_a_directory_with_only_the_older_file_reads_as_it_and_a_write_keeps_it(
    tmp_path: Path,
) -> None:
    legacy = tmp_path / run_record.LEGACY_RUN_RECORD_NAME
    legacy.write_text(json.dumps({"arm_cache_baseline": {"digest": "c" * 64}}))
    before = legacy.read_bytes()
    assert run_record.read_run_record(tmp_path) == {"arm_cache_baseline": {"digest": "c" * 64}}
    assert abx_harness.cache_baseline_digest_of(tmp_path) == "c" * 64

    abx_harness.write_run_meta(tmp_path, {"provider": "not recorded"})

    assert legacy.read_bytes() == before, "the older file is never rewritten"
    assert json.loads((tmp_path / run_record.RUN_RECORD_NAME).read_text()) == {
        "arm_cache_baseline": {"digest": "c" * 64},
        "provider": "not recorded",
    }
    assert run_record.read_run_record(tmp_path / "absent") == {}
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / run_record.RUN_RECORD_NAME).write_text("{not json")
    assert run_record.read_run_record(tmp_path / "broken") == {}


def test_the_size_record_walks_the_trials_paths_of_either_file(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def fake(run_dir: Path, worktrees: dict[str, Any], arms: Any, **_: Any) -> dict[str, Any]:
        seen.append(dict(worktrees))
        return {"total_mb": 0.0, "seconds": 0.0, "run_dir": {"mb": 0.0}, "trees": {}, "caches": {}}

    original = abx_benchmark.disk_space.run_sizes
    abx_benchmark.disk_space.run_sizes = fake  # type: ignore[assignment]
    try:
        new = tmp_path / "new"
        new.mkdir()
        (new / run_record.RUN_RECORD_NAME).write_text(
            json.dumps({"worktrees": {"x": "/p/x"}, "worktrees_made": {"x": "/used/x"}})
        )
        abx_benchmark.record_run_sizes(new, ["x"])
        old = tmp_path / "old"
        old.mkdir()
        (old / run_record.RUN_RECORD_NAME).write_text(json.dumps({"worktrees": {"x": "/p/x"}}))
        (old / run_record.LEGACY_RUN_RECORD_NAME).write_text(
            json.dumps({"worktrees": {"x": "/older/x"}})
        )
        abx_benchmark.record_run_sizes(old, ["x"])
    finally:
        abx_benchmark.disk_space.run_sizes = original  # type: ignore[assignment]
    assert seen == [{"x": "/used/x"}, {"x": "/older/x"}]
    written = json.loads((old / run_record.RUN_RECORD_NAME).read_text(encoding="utf-8"))
    assert "sizes" in written and "worktrees_made" not in written, "the size write adds one key"


# --- (b) the dump's meta block carries the free-space figures -------------------------------------


def test_the_dump_carries_the_free_space_figures(tmp_path: Path) -> None:
    record = tmp_path / run_record.RUN_RECORD_NAME
    record.write_text(json.dumps({"task": "demo"}))
    older = flow_facts._meta(tmp_path)
    assert older is not None and set(older["free_disk"]) == {"not_applicable"}
    assert "free_disk" in older["free_disk"]["not_applicable"]

    figures = {"path": "/runs", "free_gb": 401.0, "total_gb": 500.0, "required_gb": 40.0}
    record.write_text(json.dumps({"task": "demo", "free_disk": {**figures, "ok": True}}))
    meta = flow_facts._meta(tmp_path)
    assert meta is not None and meta["free_disk"] == {**figures, "ok": True}


# --- (c) the generated stage table has the test-preflight row -------------------------------------


def _stage_rows(run_dir: Path) -> list[str]:
    text = abx_flow.render(abx_flow.collect(run_dir))
    stages = text.split("### Stages", 1)[1].split("\n### ", 1)[0]
    return [ln for ln in stages.splitlines() if ln.startswith("| ")][1:]


def _with_record(tmp_path: Path, **kwargs: Any) -> tuple[Path, Path]:
    run_dir, x_dir = _run(tmp_path, **kwargs)
    (run_dir / run_record.RUN_RECORD_NAME).write_text(
        json.dumps({"started_at": T0 - 30, "task": "demo", "arms": ["x"]})
    )
    return run_dir, x_dir


def test_the_generated_stage_table_has_the_preflight_row_with_its_slack(tmp_path: Path) -> None:
    run_dir, x_dir = _with_record(tmp_path)
    _sessions(x_dir, preflight_s=80.0, first_child_at=1350)
    dump = flow_facts._x(run_dir, x_dir)["profile"]
    assert dump["stages"]["test_preflight"]["wall_s"] == 80.0

    rows = _stage_rows(run_dir)

    row = next(ln for ln in rows if "Test preflight" in ln)
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[0] == "1a" and cells[4] == "80 s"
    assert "overlapped" in cells[-1] and "off the critical path" in cells[-1]
    assert "slack 21:10" in cells[-1], "1,270 s between the preflight's end and the first child"
    # The row sits between the trigger and Business: it runs beside them.
    assert rows.index(row) == 2 and "Business Agent" in rows[3]
    # The row is the table's: the chart does not show it.
    assert (
        "Test preflight"
        not in abx_flow.render(abx_flow.collect(run_dir)).split("## Flow charts", 1)[1]
    )


def test_a_preflight_that_held_the_arm_is_marked_on_the_critical_path(tmp_path: Path) -> None:
    run_dir, x_dir = _with_record(tmp_path)
    _sessions(x_dir, preflight_s=1500.0, first_child_at=1350)
    row = next(ln for ln in _stage_rows(run_dir) if "Test preflight" in ln)
    assert "overlapped" in row and "on the critical path" in row and "150 s" in row
    assert "off the critical path" not in row


def test_the_table_and_the_dump_agree_on_whether_the_stage_exists(tmp_path: Path) -> None:
    # Roles in process: the stage comes from the trace's `done` event, the slack is a lower bound.
    run_dir, x_dir = _with_record(tmp_path / "in-process")
    row = next(ln for ln in _stage_rows(run_dir) if "Test preflight" in ln)
    assert "| 90 s |" in row and "slack at least 23:30" in row
    # A preflight timed and no child started: the row says why the slack is not known.
    (x_dir / "design.json").unlink()
    row = next(ln for ln in _stage_rows(run_dir) if "Test preflight" in ln)
    assert "overlapped" in row and "slack not recorded" in row and "design.json" in row

    # No preflight in the record: the dump has no such stage, and neither has the table.
    trace = [e for e in TRACE if e.get("node") != "test_preflight"]
    run_dir, x_dir = _with_record(tmp_path / "none", trace=trace)
    dump = flow_facts._x(run_dir, x_dir)["profile"]["stages"]["test_preflight"]
    assert set(dump) == {"not_applicable"}
    assert not [ln for ln in _stage_rows(run_dir) if "Test preflight" in ln]
    assert flow_facts.preflight_stage(run_dir, x_dir) is None


# --- (d) a setting applied through the invocation's environment is the invocation's ---------------


def test_a_setting_set_through_the_invocations_env_is_labelled_as_the_invocations(
    tmp_path: Path,
) -> None:
    root = tmp_path / "efs"
    root.mkdir()
    env = {"AA_EXECUTION_TIMEOUT": "1234"}
    overrides = overrides_module.Overrides(env=env)
    # What the worker hands over: the process environment with the invocation's `env` applied.
    environ = {**_env(tmp_path), **env}

    merged, _layers = orchestrator_server.orchestrator_settings(
        environ, overrides, root, "run-1", config_root=tmp_path / "aa-config"
    )

    assert merged.settings.execution_timeout_seconds == 1234
    assert overrides_module.SOURCE_ENV == "overrides.env"
    assert merged.sources["execution_timeout_seconds"] == overrides_module.SOURCE_ENV
    # A field the invocation did not touch is the image's, a forced one the orchestrator's.
    assert merged.sources["aws_region"] == overrides_module.SOURCE_IMAGE
    assert merged.sources["runs_dir"] == "orchestrator"

    # The same variable in the image's own environment, no `env` section: the image's.
    plain, _ = orchestrator_server.orchestrator_settings(
        environ, overrides_module.Overrides(), root, "run-2", config_root=tmp_path / "aa-config"
    )
    assert plain.sources["execution_timeout_seconds"] == overrides_module.SOURCE_IMAGE

    # A `settings` override of the same field is above the environment and keeps its own word.
    both = overrides_module.Overrides(env=env, settings={"execution_timeout_seconds": 99})
    layered, _ = orchestrator_server.orchestrator_settings(
        environ, both, root, "run-3", config_root=tmp_path / "aa-config"
    )
    assert layered.settings.execution_timeout_seconds == 99
    assert layered.sources["execution_timeout_seconds"] == overrides_module.SOURCE_OVERRIDES


def test_a_model_field_set_through_the_invocations_env_is_labelled_too(tmp_path: Path) -> None:
    root = tmp_path / "efs"
    root.mkdir()
    env = {"AA_AUTHORITY_MODEL": "another-model"}
    merged, _ = orchestrator_server.orchestrator_settings(
        {**_env(tmp_path), **env},
        overrides_module.Overrides(env=env),
        root,
        "run-1",
        config_root=tmp_path / "aa-config",
    )
    changed = {k for k, v in merged.sources.items() if v == overrides_module.SOURCE_ENV}
    assert changed and all(key.startswith("models.") and key.endswith(".id") for key in changed)
