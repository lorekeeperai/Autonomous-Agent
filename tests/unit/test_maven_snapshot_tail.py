"""A building session's
Maven reads the run's snapshot in place. `agent_main.prepare_maven_snapshot` sets `MAVEN_ARGS` to the
`maven.repo.local.tail` of a `maven_cache_dir` that is not the session's own `~/.m2`, writes the
offline `settings.xml` when none exists, and records one `container`/`maven_snapshot` event; the
home's own cache, an unset cache and a cache without `repository/` change nothing (docker's
case). `run_agent` calls it for building kinds only, after the workspace check and before
the Lorekeeper client opens. Hermetic: a temporary home, `MAVEN_ARGS` restored by `monkeypatch`.
"""

from __future__ import annotations

import inspect
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.agent_main import (
    MAVEN_ARGS_ENV,
    MAVEN_CONFIG_ENV,
    MAVEN_OFFLINE_SETTINGS_XML,
    MAVEN_SNAPSHOT_PHASE,
    MAVEN_TAIL_PROPERTY,
    prepare_maven_snapshot,
    run_agent,
)
from autonomous_agent.agent_protocol import KIND_PREFLIGHT, KIND_ROLE, AgentSpec
from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.test_preflight import PreflightReport
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from tests.unit.test_agent_main import FakeAgent, FakeClient, _launch, _requirement_set, _settings

OFFLINE = re.compile(r"<offline>\s*true\s*</offline>")


def _snapshot_events(run_dir: Path) -> list[dict[str, Any]]:
    """Every `container`/`maven_snapshot` event in the run directory's trace; none when no trace."""
    trace = run_dir / "trace.jsonl"
    if not trace.exists():
        return []
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    return [
        e for e in events if e.get("node") == "container" and e.get("phase") == MAVEN_SNAPSHOT_PHASE
    ]


def _cache(root: Path, name: str = "snap") -> Path:
    """A snapshot's `m2/` holding `repository/` - what `maven_cache_dir` names under AgentCore."""
    cache = root / name / "m2"
    (cache / "repository").mkdir(parents=True)
    return cache


def _tail_arg(cache: Path) -> str:
    return f"-D{MAVEN_TAIL_PROPERTY}={cache / 'repository'}"


def test_a_foreign_cache_becomes_the_tail_and_maven_goes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tmp home, a tmp cache with `repository/`: `MAVEN_ARGS` carries the tail, `settings.xml` is
    written offline, the event is recorded with the four keys (and the role)."""
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    cache = _cache(tmp_path)
    settings = _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(cache))
    ledger = new_run(settings, "run-1")

    record = prepare_maven_snapshot(settings, {}, home, ledger=ledger, role="developer[S-1]")

    assert record is not None
    assert os.environ[MAVEN_ARGS_ENV] == _tail_arg(cache)
    assert record["maven_args"] == _tail_arg(cache)
    assert record["tail"] == str(cache / "repository")
    assert record["head"] == str(home / ".m2" / "repository")
    assert record["offline"] is True and record["settings_written"] is True
    written = home / ".m2" / "settings.xml"
    assert written.read_text(encoding="utf-8") == MAVEN_OFFLINE_SETTINGS_XML
    assert OFFLINE.search(MAVEN_OFFLINE_SETTINGS_XML)
    events = _snapshot_events(Path(ledger["run_dir"]))
    assert len(events) == 1
    event = events[0]
    assert event["role"] == "developer[S-1]"
    for key in ("tail", "head", "offline", "settings_written"):
        assert event[key] == record[key], key
    # The constants Maven and the operator read.
    assert MAVEN_ARGS_ENV == "MAVEN_ARGS" and MAVEN_TAIL_PROPERTY == "maven.repo.local.tail"
    assert MAVEN_CONFIG_ENV == "MAVEN_CONFIG"
    # The product's copy of the arm cache's offline settings: the same `<settings>` document, a
    # provenance comment of its own.
    from autonomous_agent.harness.arm_cache import MAVEN_OFFLINE_SETTINGS

    def body(xml: str) -> str:
        return re.sub(r"<!--.*?-->\s*", "", xml, flags=re.DOTALL)

    assert body(MAVEN_OFFLINE_SETTINGS_XML) == body(MAVEN_OFFLINE_SETTINGS)
    assert (
        "agent_main" in MAVEN_OFFLINE_SETTINGS_XML and "arm_cache" not in MAVEN_OFFLINE_SETTINGS_XML
    )
    # `MAVEN_CONFIG` names the session's `.m2` when set (the developer images set it): the head and the
    # settings file follow it.
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    config_m2 = tmp_path / "config-m2"
    record2 = prepare_maven_snapshot(settings, {MAVEN_CONFIG_ENV: str(config_m2)}, home)
    assert record2 is not None and record2["head"] == str(config_m2 / "repository")
    assert (config_m2 / "settings.xml").read_text(encoding="utf-8") == MAVEN_OFFLINE_SETTINGS_XML


def test_an_existing_maven_args_and_settings_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operator's `MAVEN_ARGS` keeps its place in front of the tail; an existing `settings.xml`
    is left untouched (`settings_written: false`) and `offline` says what it carries."""
    monkeypatch.setenv(MAVEN_ARGS_ENV, "-Dstyle.color=never")
    home = tmp_path / "home"
    m2 = home / ".m2"
    m2.mkdir(parents=True)
    own = "<settings><mirrors/></settings>\n"
    (m2 / "settings.xml").write_text(own, encoding="utf-8")
    cache = _cache(tmp_path)
    settings = _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(cache))
    ledger = new_run(settings, "run-2")

    record = prepare_maven_snapshot(
        settings, {MAVEN_ARGS_ENV: "-Dstyle.color=never"}, home, ledger=ledger
    )

    assert record is not None
    assert os.environ[MAVEN_ARGS_ENV] == f"-Dstyle.color=never {_tail_arg(cache)}"
    assert record["maven_args"] == os.environ[MAVEN_ARGS_ENV]
    assert (m2 / "settings.xml").read_text(encoding="utf-8") == own
    assert record["settings_written"] is False and record["offline"] is False
    events = _snapshot_events(Path(ledger["run_dir"]))
    assert len(events) == 1 and events[0]["settings_written"] is False
    assert events[0]["offline"] is False
    # An existing settings.xml that is already offline: kept, and reported offline.
    monkeypatch.setenv(MAVEN_ARGS_ENV, "-q")
    home2 = tmp_path / "home2"
    (home2 / ".m2").mkdir(parents=True)
    (home2 / ".m2" / "settings.xml").write_text(MAVEN_OFFLINE_SETTINGS_XML, encoding="utf-8")
    record2 = prepare_maven_snapshot(settings, {MAVEN_ARGS_ENV: "-q"}, home2)
    assert record2 is not None
    assert record2["settings_written"] is False and record2["offline"] is True
    assert os.environ[MAVEN_ARGS_ENV] == f"-q {_tail_arg(cache)}"
    # A blank `MAVEN_ARGS` is no prefix.
    monkeypatch.setenv(MAVEN_ARGS_ENV, "   ")
    record3 = prepare_maven_snapshot(settings, {MAVEN_ARGS_ENV: "   "}, home2)
    assert record3 is not None and os.environ[MAVEN_ARGS_ENV] == _tail_arg(cache)


def test_the_home_cache_and_an_unset_cache_change_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cache == `<home>/.m2` (docker's bind-mounted per-trial copy) -> `None`, no env, no file, no
    event; a link to it the same (`samefile`); `MAVEN_CONFIG` naming it the same; unset -> the same;
    a cache without `repository/` -> the same."""
    monkeypatch.setenv(MAVEN_ARGS_ENV, "-Dkeep=me")
    home = tmp_path / "home"
    m2 = home / ".m2"
    (m2 / "repository").mkdir(parents=True)

    def unchanged(run_id: str, settings: Settings, environ: dict[str, str]) -> None:
        ledger = new_run(settings, run_id)
        assert prepare_maven_snapshot(settings, environ, home, ledger=ledger) is None
        assert os.environ[MAVEN_ARGS_ENV] == "-Dkeep=me"
        assert not (m2 / "settings.xml").exists()
        assert _snapshot_events(Path(ledger["run_dir"])) == []

    # The cache is the home's `.m2` itself.
    unchanged("r-home", _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(m2)), {})
    # ... through a link (a bind mount is the same inode too).
    link = tmp_path / "cache-link"
    link.symlink_to(m2)
    unchanged("r-link", _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(link)), {})
    # ... or named by `MAVEN_CONFIG`.
    config_m2 = tmp_path / "config-m2"
    (config_m2 / "repository").mkdir(parents=True)
    unchanged(
        "r-config",
        _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(config_m2)),
        {MAVEN_CONFIG_ENV: str(config_m2)},
    )
    assert not (config_m2 / "settings.xml").exists()
    # Unset.
    unset = _settings(tmp_path)
    assert unset.maven_cache_dir is None
    unchanged("r-unset", unset, {})
    # A directory without `repository/`, and a path that does not exist.
    empty = tmp_path / "empty-m2"
    empty.mkdir()
    unchanged("r-empty", _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(empty)), {})
    unchanged("r-absent", _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(tmp_path / "absent")), {})


def test_run_agent_prepares_the_snapshot_for_building_kinds_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through `run_agent` with stand-ins: a preflight kind gets the event (before the Lorekeeper
    client opens, after the workspace check), the business role does not."""
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    cache = _cache(tmp_path)
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true", AA_MAVEN_CACHE_DIR=str(cache))
    spec = AgentSpec(kind=KIND_PREFLIGHT, role="developer", label="developer[test_preflight]")
    inner = FakeAgent(
        PreflightReport(command="mvn test", tests_passed=1), tool_names=sorted(SANDBOX_TOOLS)
    )

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        return SimpleNamespace(
            integration=FakeAgent(None), test_preflight=SimpleNamespace(agent=inner)
        )

    seen_at_client: list[str | None] = []

    def client_factory(s: Settings, env: dict[str, str]) -> FakeClient:
        seen_at_client.append(os.environ.get(MAVEN_ARGS_ENV))
        return FakeClient()

    agent_dir = _launch(tmp_path / "a", spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=roles_builder,
        client_factory=client_factory,
        sandbox_factory=lambda s: object(),
        home=home,
    )
    assert output.ok and output.model == "PreflightReport", output.failure
    assert os.environ[MAVEN_ARGS_ENV] == _tail_arg(cache)
    assert seen_at_client == [_tail_arg(cache)], "set before the client opened"
    assert (home / ".m2" / "settings.xml").read_text(encoding="utf-8") == MAVEN_OFFLINE_SETTINGS_XML
    events = _snapshot_events(agent_dir)
    assert len(events) == 1
    assert events[0]["role"] == "developer[test_preflight]"
    assert events[0]["tail"] == str(cache / "repository")
    assert events[0]["head"] == str(home / ".m2" / "repository")
    assert events[0]["offline"] is True and events[0]["settings_written"] is True
    # The business role: no env, no file, no event.
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    home2 = tmp_path / "home2"
    home2.mkdir()
    spec_business = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir2 = _launch(tmp_path / "b", spec_business, settings)
    output2 = run_agent(
        agent_dir2,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            business=FakeAgent(_requirement_set()), developer_factory=None
        ),
        client_factory=client_factory,
        home=home2,
    )
    assert output2.ok and output2.model == "RequirementSet", output2.failure
    assert MAVEN_ARGS_ENV not in os.environ
    assert not (home2 / ".m2").exists()
    assert _snapshot_events(agent_dir2) == []
    # After the workspace check: a refused mapping sets nothing.
    workspace = tmp_path / "wt"
    workspace.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    home3 = tmp_path / "home3"
    home3.mkdir()
    agent_dir3 = _launch(tmp_path / "c", spec, settings)
    output3 = run_agent(
        agent_dir3,
        env={},
        roles_builder=roles_builder,
        client_factory=client_factory,
        sandbox_factory=lambda s: object(),
        workspace=workspace,
        container_workspace=other,
        home=home3,
    )
    assert output3.ok is False and "WorkspaceNotMapped" in output3.failure
    assert MAVEN_ARGS_ENV not in os.environ and not (home3 / ".m2").exists()
    assert _snapshot_events(agent_dir3) == []
    # The default home is the process's.
    assert inspect.signature(run_agent).parameters["home"].default is None
