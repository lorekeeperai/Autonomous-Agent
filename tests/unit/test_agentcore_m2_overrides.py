"""The multirepo Maven
overrides (`multirepo_m2_overrides`) reach AgentCore too.

(a) Agent arms: `local_first_launch_cache` puts `m2_overrides` into the launch's `cache` only when
non-empty; `ArmLauncher` carries the key into `arm-launch.json`; the arm server accepts it (absent =
nothing) and `_seed_cache` writes each override into `<local cache>/m2/<relpath>` - never into the
chained snapshot. (b) Arm X: `Settings.maven_overrides` round-trips through `settings.json`,
`arm_x_settings(maven_overrides=)` sets it, and `prepare_maven_snapshot` writes each override into the
session's own `.m2` (the head Maven reads before the tail), naming them in the `maven_snapshot` event
as `overrides_written`; the docker shape (cache = the session's `.m2`) writes nothing.

Synthetic names throughout (`org.example`, `widget`). Hermetic: `tmp_path`, `sh -c` as the CLI.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.agent_main import MAVEN_ARGS_ENV, prepare_maven_snapshot
from autonomous_agent.agent_protocol import settings_from_json, settings_to_json
from autonomous_agent.harness.abx_harness import arm_x_settings, local_first_launch_cache
from autonomous_agent.ledger import new_run
from extensions.agentcore import arm_server, local_tree
from extensions.agentcore.arm_launch import ArmLauncher
from tests.unit.test_agent_main import _settings
from tests.unit.test_arm_cache_local import (
    ARN,
    INVOCATION_ID,
    RUN_ID,
    _FakeSessionClient,
    _launch_file,
    _mirror,
    _snapshot,
)
from tests.unit.test_maven_snapshot_tail import _cache, _snapshot_events

REL = "repository/org/example/widget-parent/1.0/widget-parent-1.0.pom"
OVERLAID = "<project><!-- overlaid --></project>\n"
ORIGINAL = "<project><!-- snapshot --></project>\n"


# --- (a) the agent arms ----------------------------------------------------------------------------


def test_launch_cache_carries_overrides_only_when_non_empty(tmp_path: Path) -> None:
    worktree = tmp_path / RUN_ID / "wt-a-1"
    for given in (None, {}):
        cache = local_first_launch_cache(worktree, m2_overrides=given, snapshot_lookup=lambda: None)
        assert set(cache) == {"placeholder", "snapshot"}, given
        assert cache["snapshot"] is None
    cache = local_first_launch_cache(
        worktree, m2_overrides={REL: OVERLAID}, snapshot_lookup=lambda: tmp_path / "snap"
    )
    assert cache["m2_overrides"] == {REL: OVERLAID}
    assert cache["snapshot"] == str(tmp_path / "snap")


def test_launcher_writes_overrides_into_the_document_only_when_given(tmp_path: Path) -> None:
    run_dir = tmp_path / RUN_ID
    placeholder = run_dir / "wt-a-1"
    common: dict[str, Any] = {
        "run_dir": run_dir,
        "arm": "a",
        "trial": 1,
        "argv": ["claude", "-p", "do"],
        "cwd": placeholder,
        "env": {},
        "stream_path": run_dir / "stream-a-1.jsonl",
        "timeout_s": 30,
        "invocation_id": INVOCATION_ID,
        "origin": {"source": str(tmp_path / "corpora"), "pin": "a" * 40, "patches": []},
        "tree_placeholder": str(placeholder),
        "diff_path": run_dir / "diff-a-1.patch",
    }
    base = {"placeholder": str(run_dir / "cache-a-1"), "snapshot": None}

    plain = _FakeSessionClient()
    ArmLauncher(plain, ARN, poll_s=0.01, status_probe_s=0.02).launch(**common, cache=base)
    assert plain.launched is not None and set(plain.launched["cache"]) == {
        "placeholder",
        "snapshot",
    }

    carried = _FakeSessionClient()
    ArmLauncher(carried, ARN, poll_s=0.01, status_probe_s=0.02).launch(
        **common, cache={**base, "m2_overrides": {REL: OVERLAID}}
    )
    assert carried.launched is not None
    assert carried.launched["cache"]["m2_overrides"] == {REL: OVERLAID}


def test_server_seeds_the_override_and_leaves_the_snapshot_untouched(tmp_path: Path) -> None:
    source, pin = _mirror(tmp_path)
    snapshot = _snapshot(tmp_path)
    in_snapshot = snapshot / "m2" / REL
    in_snapshot.parent.mkdir(parents=True)
    in_snapshot.write_text(ORIGINAL, encoding="utf-8")
    work = tmp_path / "work"
    run_dir = tmp_path / "aa" / "runs" / RUN_ID
    cache_placeholder = str(run_dir / "cache-a-1")
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        ["sh", "-c", f"cat {cache_placeholder}/m2/{REL} > {run_dir}/seen.pom"],
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(run_dir / "wt-a-1"),
        diff_path=str(run_dir / "diff-a-1.patch"),
        cache={
            "placeholder": cache_placeholder,
            "snapshot": str(snapshot),
            "m2_overrides": {REL: OVERLAID},
        },
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.cache is not None and launch.cache["m2_overrides"] == {REL: OVERLAID}

    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["returncode"] == 0, record["stderr_tail"]
    assert (run_dir / "seen.pom").read_text(encoding="utf-8") == OVERLAID
    assert in_snapshot.read_text(encoding="utf-8") == ORIGINAL, "the snapshot is never written"
    assert record["cache"]["how"] == "chained"
    assert record["cache"]["overrides_written"] == [REL]


def test_server_without_overrides_parses_as_before(tmp_path: Path) -> None:
    root, launch_file, _ = _launch_file(
        tmp_path,
        ["true"],
        origin={"source": str(tmp_path), "pin": "a" * 40, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(tmp_path / "aa" / "runs" / RUN_ID / "wt-a-1"),
        diff_path=str(tmp_path / "aa" / "runs" / RUN_ID / "diff-a-1.patch"),
        cache={"placeholder": "/x/cache-a-1", "snapshot": None},
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.cache == {"placeholder": "/x/cache-a-1", "snapshot": None}


@pytest.mark.parametrize(
    "overrides",
    [
        {"/etc/passwd": "x"},
        {"repository/../../escape.pom": "x"},
        {"": "x"},
        {REL: 1},
        ["not", "a", "mapping"],
    ],
)
def test_server_refuses_a_malformed_override(tmp_path: Path, overrides: Any) -> None:
    root, launch_file, _ = _launch_file(
        tmp_path,
        ["true"],
        origin={"source": str(tmp_path), "pin": "a" * 40, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(tmp_path / "aa" / "runs" / RUN_ID / "wt-a-1"),
        diff_path=str(tmp_path / "aa" / "runs" / RUN_ID / "diff-a-1.patch"),
        cache={"placeholder": "/x/cache-a-1", "snapshot": None, "m2_overrides": overrides},
    )
    with pytest.raises(arm_server.LaunchFileError, match="m2_overrides"):
        arm_server.read_launch_file(launch_file, root=root)


# --- (b) arm X's sessions --------------------------------------------------------------------------


def test_settings_round_trip_maven_overrides(tmp_path: Path) -> None:
    import dataclasses

    plain = _settings(tmp_path)
    assert dict(plain.maven_overrides) == {}
    data = settings_to_json(plain)
    assert data["maven_overrides"] == {}
    assert settings_from_json(json.loads(json.dumps(data))) == plain

    given = dataclasses.replace(plain, maven_overrides={REL: OVERLAID})
    back = settings_from_json(json.loads(json.dumps(settings_to_json(given))))
    assert dict(back.maven_overrides) == {REL: OVERLAID}


def test_arm_x_settings_sets_maven_overrides(tmp_path: Path) -> None:
    env = {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_AUTHORITY_MODEL": "a-model",
        "AA_IMPLEMENTER_MODEL": "i-model",
    }
    plain = arm_x_settings(tmp_path / "runs", tmp_path / "artifacts", env)
    assert dict(plain.maven_overrides) == {}
    given = arm_x_settings(
        tmp_path / "runs", tmp_path / "artifacts", env, maven_overrides={REL: OVERLAID}
    )
    assert dict(given.maven_overrides) == {REL: OVERLAID}


def test_session_writes_the_override_into_its_own_m2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    cache = _cache(tmp_path)
    in_snapshot = cache / REL
    in_snapshot.parent.mkdir(parents=True)
    in_snapshot.write_text(ORIGINAL, encoding="utf-8")
    settings = dataclasses.replace(
        _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(cache)), maven_overrides={REL: OVERLAID}
    )
    ledger = new_run(settings, "run-1")

    record = prepare_maven_snapshot(settings, {}, home, ledger=ledger, role="developer[S-1]")

    assert record is not None
    head = home / ".m2" / REL
    assert head.read_text(encoding="utf-8") == OVERLAID
    assert in_snapshot.read_text(encoding="utf-8") == ORIGINAL
    assert record["overrides_written"] == [str(head)]
    events = _snapshot_events(Path(ledger["run_dir"]))
    assert events and events[-1]["overrides_written"] == [str(head)]


def test_session_without_overrides_records_no_key_and_docker_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    cache = _cache(tmp_path)
    record = prepare_maven_snapshot(_settings(tmp_path, AA_MAVEN_CACHE_DIR=str(cache)), {}, home)
    assert record is not None and "overrides_written" not in record

    # Docker's shape: the cache *is* the session's `.m2` - nothing set, nothing written.
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    m2 = _cache(tmp_path, "docker")
    settings = dataclasses.replace(
        _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(m2)), maven_overrides={REL: OVERLAID}
    )
    assert prepare_maven_snapshot(settings, {"MAVEN_CONFIG": str(m2)}, home) is None
    assert not (m2 / REL).exists()
    assert MAVEN_ARGS_ENV not in os.environ


def test_run_arm_x_keyword_rides_only_when_non_empty() -> None:
    from autonomous_agent.harness.abx_harness import _maven_overrides_keyword

    assert _maven_overrides_keyword(None) == {}
    assert _maven_overrides_keyword({}) == {}
    assert _maven_overrides_keyword({REL: OVERLAID}) == {"maven_overrides": {REL: OVERLAID}}
