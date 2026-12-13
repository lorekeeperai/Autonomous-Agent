"""End-to-end test of the AgentCore build path: snapshot, install rule, residue sweep, keyed locks.

One test, ten numbered assertion groups:

1. `prepare_maven_snapshot` on a cache holding `repository/` outside a temporary home sets `MAVEN_ARGS`
   to the tail, writes the offline `settings.xml` and records the `container`/`maven_snapshot` event;
   the home's own `.m2` as the cache changes nothing;
2. `process_environment_defaults` names `AA_ARM_CACHE_BASELINE` only when `current` resolves to a
   snapshot; `check_maven_snapshot` refuses an absent snapshot, a `digest.txt` that disagrees with the
   manifest and a client digest that differs, and passes a consistent one; `CHECKS` carries the name;
3. a fake snapshot round-trips through `iter_chunks` -> `receive_chunk` -> `finish` on a temporary
   root with `current` re-pointed and the digest verified; a tampered part is refused;
4. `is_install_command` on the brief's lines, `maven_install_violation` naming the rule, an
   integration-shaped guard cancelling softly with a `refused` event whose `rule` is `install`;
5. `sweep_m2_residue` removes exactly the three residue shapes from a fixture repository and keeps a
   dependency jar;
6. `raise_nofile_limit` leaves soft == hard;
7. the two briefs carry the hygiene sentences and `base.Dockerfile` names `procps-ng` (the whole-tree
   run reads `mvn -o -fae test`, no `-T`: the session's hard open-files limit is 1024);
8. `lock_keys` over the fixture reactor; two disjoint builds overlap in time, two `-am` builds through
   `common` serialise, the whole tree serialises against a module, every locked command writes a
   `released` event with `held_s`;
9. `capture_diff` of a worktree with an untracked `.aa-build.lock` carries no section for it;
10. the README, the operator guide and the gotchas name the snapshot step, the `install` rule, the
    open-files limit and the entry's date.
"""

from __future__ import annotations

import asyncio
import os
import resource
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import agent_main
from autonomous_agent.agent_main import MAVEN_ARGS_ENV, MAVEN_TAIL_PROPERTY, prepare_maven_snapshot
from autonomous_agent.build_commands import is_build_command, is_install_command
from autonomous_agent.config import BUILD_LOCK_FILE
from autonomous_agent.guardrails.hooks import (
    PHASE_REFUSED,
    RULE_INSTALL,
    TRACE_NODE_GUARDRAIL,
    maven_install_violation,
)
from autonomous_agent.harness import corpus, maven, multirepo
from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV, describe_baseline
from autonomous_agent.ledger import read_trace
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles import factory
from autonomous_agent.roles.sandbox import PHASE_RELEASED, PHASE_WAITED, BuildLockedSandbox
from extensions.agentcore import efs, m2_snapshot, orchestrator_server, preflight
from extensions.agentcore.agent_server import raise_nofile_limit
from tests.unit.test_agentcore_benchmark_backend import _snapshot
from tests.unit.test_build_lock import _events, _Inner, _ledger, _overlap
from tests.unit.test_maven_install_guard import _event, _integration
from tests.unit.test_maven_install_guard import _ledger as _guard_ledger
from tests.unit.test_maven_reactor import write_fixture_reactor

ROOT = Path(__file__).resolve().parents[2]
_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@x",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@x",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _run(sandbox: BuildLockedSandbox, command: str) -> Any:
    return sandbox.execute(command)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_exit_criteria_agentcore_build_performance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. The session reads the snapshot as Maven's tail, offline, with a writable head ----------
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    cache = tmp_path / "snap" / "m2"
    (cache / "repository").mkdir(parents=True)
    (tmp_path / "l1").mkdir()
    ledger = _ledger(tmp_path / "l1", "developer[S-1]")
    settings: Any = SimpleNamespace(maven_cache_dir=str(cache))
    record = prepare_maven_snapshot(settings, {}, home, ledger=ledger, role="developer[S-1]")
    assert record is not None
    assert os.environ[MAVEN_ARGS_ENV] == f"-D{MAVEN_TAIL_PROPERTY}={cache / 'repository'}"
    assert record["offline"] is True and record["settings_written"] is True
    assert "<offline>true</offline>" in _text(home / ".m2" / "settings.xml")
    events = [
        e
        for e in read_trace(ledger)
        if e["node"] == agent_main.CONTAINER_NODE and e["phase"] == agent_main.MAVEN_SNAPSHOT_PHASE
    ]
    assert len(events) == 1 and events[0]["tail"] == str(cache / "repository")
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    own = home / ".m2"
    (own / "repository").mkdir(parents=True, exist_ok=True)
    assert prepare_maven_snapshot(SimpleNamespace(maven_cache_dir=str(own)), {}, home) is None
    assert MAVEN_ARGS_ENV not in os.environ
    assert prepare_maven_snapshot(SimpleNamespace(maven_cache_dir=None), {}, home) is None

    # --- 2. The orchestrator names the snapshot; the preflight checks it --------------------------
    assert "maven_snapshot" in preflight.CHECKS
    assert preflight.CHECKS.index("maven_snapshot") < preflight.CHECKS.index("budget")
    bare = tmp_path / "efs-bare"
    efs.ensure_layout(bare)
    assert ARM_CACHE_BASELINE_ENV not in orchestrator_server.process_environment_defaults(bare)
    absent = preflight.check_maven_snapshot(bare)
    assert absent["ok"] is False and "no Maven snapshot" in absent["detail"]
    root = tmp_path / "efs"
    efs.ensure_layout(root)
    digest = _snapshot(root)
    defaults = orchestrator_server.process_environment_defaults(root)
    assert defaults[ARM_CACHE_BASELINE_ENV] == str(root / efs.M2_DIR / efs.CURRENT_SNAPSHOT)
    baseline = describe_baseline(Path(defaults[ARM_CACHE_BASELINE_ENV]))
    assert baseline is not None and baseline.digest == digest and baseline.maven_offline
    green = preflight.check_maven_snapshot(root, digest)
    assert green["ok"] is True and "matches the client's digest" in green["detail"]
    assert preflight.check_maven_snapshot(root, "0" * 64)["ok"] is False
    snapshot = efs.current_snapshot(root)
    assert snapshot is not None
    (snapshot / efs.DIGEST_FILE).write_text("f" * 64 + "\n", encoding="utf-8")
    disagreeing = preflight.check_maven_snapshot(root)
    assert disagreeing["ok"] is False and efs.DIGEST_FILE in disagreeing["detail"]

    # --- 3. The operator's snapshot round-trips through the chunked publish -----------------------
    source = tmp_path / "operator-snapshot"
    for name in ("org/a/b/1.0/b-1.0.jar", "org/a/b/1.0/b-1.0.pom", "fdse/x/1.0/x-1.0.jar"):
        target = source / "m2" / "repository" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((name * 50).encode("utf-8"))
    local = describe_baseline(source)
    assert local is not None
    target_root = tmp_path / "efs-publish"
    efs.ensure_layout(target_root)
    chunks = list(m2_snapshot.iter_chunks(source, chunk_bytes=4096))
    assert len(chunks) > 1 and all(c.total == len(chunks) for c in chunks)
    for chunk in chunks:
        answer = m2_snapshot.receive_chunk(target_root, chunk.as_payload())
        assert "error" not in answer
    done = m2_snapshot.finish(target_root, {"digest": local.digest, "total": len(chunks)})
    assert done["digest"] == local.digest and "error" not in done
    published = efs.current_snapshot(target_root)
    assert published is not None and published.name == f"{efs.SNAPSHOT_PREFIX}{local.digest}"
    assert _text(published / efs.DIGEST_FILE).strip() == local.digest
    assert preflight.check_maven_snapshot(target_root, local.digest)["ok"] is True
    tampered_root = tmp_path / "efs-tampered"
    efs.ensure_layout(tampered_root)
    payloads = [c.as_payload() for c in chunks]
    broken = dict(payloads[0])
    broken["data"] = payloads[0]["data"][::-1]
    m2_snapshot.receive_chunk(tampered_root, broken)
    for payload in payloads[1:]:
        m2_snapshot.receive_chunk(tampered_root, payload)
    refused = m2_snapshot.finish(tampered_root, {"digest": local.digest, "total": len(chunks)})
    assert "error" in refused
    assert efs.current_snapshot(tampered_root) is None

    # --- 4. mvn install/deploy refused for every role, the event names the rule -------------------
    for line in (
        "mvn install",
        "mvn -T 2 -DskipTests install",
        "mvn clean install -pl x",
        "./mvnw deploy",
        "nohup mvn -q install &",
        "timeout 600 mvn install",
        "env FOO=1 mvn deploy:deploy",
    ):
        assert is_install_command(line), line
        assert maven_install_violation(line) is not None, line
    for line in ("mvn help:evaluate -Dexpression=project.version", "mvn -o -pl x test"):
        assert not is_install_command(line), line
        assert maven_install_violation(line) is None, line
    (tmp_path / "g").mkdir()
    guard_ledger = _guard_ledger(tmp_path / "g", role=factory.INTEGRATION_LABEL)
    guard = _integration(guard_ledger)
    event = _event("cd /workspace && mvn -DskipTests -T 2 install")
    guard._before_tool_call(event)
    assert event.cancel_tool and "install" in str(event.cancel_tool)
    refused_events = [
        e
        for e in read_trace(guard_ledger)
        if e["node"] == TRACE_NODE_GUARDRAIL and e["phase"] == PHASE_REFUSED
    ]
    assert len(refused_events) == 1 and refused_events[0]["rule"] == RULE_INSTALL

    # --- 5. The gate repository's residue sweep ---------------------------------------------------
    repository = tmp_path / "gate-m2" / "repository"
    for name in (
        "fdse/microservice/ts-x/1.0/ts-x-1.0.jar",
        "org/services/ts-common/0.1.0/ts-common-0.1.0.jar",
        "com/example/ts-y.jar",
        "org/springframework/spring-core/6.1.0/spring-core-6.1.0.jar",
    ):
        target = repository / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
    found = {str(p.relative_to(repository)) for p in maven.find_m2_residue(repository)}
    assert found == {"fdse/microservice", "org/services", "com/example/ts-y.jar"}
    report = maven.sweep_m2_residue(repository)
    assert len(report.removed) == 3 and report.failed == []
    assert (repository / "org/springframework/spring-core/6.1.0/spring-core-6.1.0.jar").exists()
    assert not (repository / "fdse/microservice").exists()
    assert not (repository / "org/services").exists()
    assert not (repository / "com/example/ts-y.jar").exists()
    assert maven.find_m2_residue(tmp_path / "nowhere") == []

    # --- 6. The open-files limit ------------------------------------------------------------------
    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        soft, hard = before
        if soft == hard and soft > 1:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft - 1, hard))
        raised = raise_nofile_limit()
        assert "error" not in raised
        assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] == raised["hard"] == raised["after"]
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, before)

    # --- 7. The briefs and the base image ----------------------------------------------------------
    brief = factory.integration_brief()
    assert "Never `mvn install` or `deploy`" in brief
    # The session's hard open-files limit is 1024, so the whole-tree run has no `-T`.
    assert "`mvn -o -fae test`" in brief and "one bounded command" in brief
    assert "-T" not in brief
    assert len(brief.split()) < 640
    child = factory._developer_run_section(
        Path("/w"),
        True,
        shell=True,  # nosec B604 - a flag of the brief builder, no process is started
        story="S-1",
    )
    assert "Add `-am` only when your story changes a module" in child
    assert "mvn -o -q -pl <module> -am test" in child
    dockerfile = _text(ROOT / "autonomous_agent" / "images" / "base.Dockerfile")
    assert "procps-ng" in dockerfile

    # --- 8. Keyed build locks ----------------------------------------------------------------------
    workspace = write_fixture_reactor(tmp_path / "ws")
    assert lock_keys("mvn -o -q -pl a -am test", workspace) == frozenset({"a", "common"})
    assert lock_keys("mvn -o -q -pl c test", workspace) == frozenset({"c"})
    assert lock_keys("mvn -o -fae -T 2 test", workspace) == frozenset({WHOLE_TREE})
    assert lock_keys("cat x | grep mvn", workspace) is None
    assert not is_build_command("cat ts-c/target/surefire-reports/x.txt | grep mvn")
    lock = workspace / BUILD_LOCK_FILE
    (tmp_path / "l8").mkdir()
    lock_ledger = _ledger(tmp_path / "l8", "developer[S-1]", "developer[S-2]", "developer[S-3]")
    one, two = _Inner(hold=0.3), _Inner(hold=0.3)
    first = BuildLockedSandbox(one, lock_path=lock, ledger=lock_ledger, role="developer[S-1]")
    second = BuildLockedSandbox(two, lock_path=lock, ledger=lock_ledger, role="developer[S-2]")

    async def disjoint() -> None:
        await asyncio.gather(
            _run(first, "mvn -o -q -pl a test"), _run(second, "mvn -o -q -pl c test")
        )

    started = time.monotonic()
    asyncio.run(disjoint())
    assert _overlap(one.intervals[0], two.intervals[0])
    assert time.monotonic() - started < 0.55
    assert _events(lock_ledger, PHASE_WAITED) == []
    released = _events(lock_ledger, PHASE_RELEASED)
    assert {e["key"] for e in released} == {"a", "c"}
    assert all(e["held_s"] >= 0.3 for e in released)
    three, four = _Inner(hold=0.25), _Inner(hold=0.25)
    third = BuildLockedSandbox(three, lock_path=lock, ledger=lock_ledger, role="developer[S-1]")
    fourth = BuildLockedSandbox(four, lock_path=lock, ledger=lock_ledger, role="developer[S-3]")

    async def shared_upstream() -> None:
        await asyncio.gather(
            _run(third, "mvn -o -q -pl a -am test"), _run(fourth, "mvn -o -q -pl b -am test")
        )

    asyncio.run(shared_upstream())
    assert not _overlap(three.intervals[0], four.intervals[0])
    waited = _events(lock_ledger, PHASE_WAITED)
    assert len(waited) == 1 and "common" in waited[0]["key"]
    five, six = _Inner(hold=0.25), _Inner(hold=0.25)
    fifth = BuildLockedSandbox(five, lock_path=lock, ledger=lock_ledger, role="developer[S-1]")
    sixth = BuildLockedSandbox(six, lock_path=lock, ledger=lock_ledger, role="developer[S-2]")

    async def whole_tree() -> None:
        await asyncio.gather(_run(fifth, "mvn -o -fae test"), _run(sixth, "mvn -o -q -pl c test"))

    asyncio.run(whole_tree())
    assert not _overlap(five.intervals[0], six.intervals[0])
    assert len(_events(lock_ledger, PHASE_RELEASED)) == 6
    assert sorted(p.name for p in workspace.iterdir()) == [
        BUILD_LOCK_FILE,
        "a",
        "b",
        "c",
        "common",
        "pom.xml",
    ]

    # --- 9. The lock file stays out of the patch ---------------------------------------------------
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=repo)
    _git("add", "a.py", cwd=repo)
    _git("commit", "-q", "-m", "pin", cwd=repo)
    pin = _git("rev-parse", "HEAD", cwd=repo).strip()
    (repo / BUILD_LOCK_FILE).write_text("", encoding="utf-8")
    (repo / "new.txt").write_text("hello\n", encoding="utf-8")
    patch = corpus.capture_diff(repo, pin)
    assert "diff --git a/new.txt b/new.txt" in patch
    assert BUILD_LOCK_FILE not in patch
    assert corpus.BUILD_LOCK_FILE == multirepo.BUILD_LOCK_FILE == BUILD_LOCK_FILE

    # --- 10. The documents --------------------------------------------------------------------------
    readme = _text(ROOT / "README.md")
    gotchas = _text(ROOT / "docs" / "gotchas.md")
    guide = _text(ROOT / "docs/operator-guide.md")
    assert "publish-m2-snapshot" in readme and "publish-m2-snapshot" in guide
    assert "install" in gotchas and "Too many open files" in gotchas and "29:44" in gotchas
