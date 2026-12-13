"""End-to-end test of local-first sessions on AgentCore: members origins, caches and records.

One test, eleven numbered assertion groups:

1. a members origin round-trips and a single-tree origin's JSON is byte-identical to before;
2. `materialise` of a two-member origin with a two-repository patch yields both clones patched, `bases`
   per repository, and `multi_patch` equal to `multirepo.collect` byte for byte before any change;
3. `land_multi` on a root lacking a member clones it and applies;
4. `choose_storage("agentcore", "multirepo", env)` is `local-first` and a synthetic agentcore multirepo
   run-meta carries it with `worktrees.x` under the work root;
5. the arm server substitutes the cache placeholder and chains the snapshot; the exit record carries
   `cache_seeded_s`;
6. `flow_facts` on a run with `launches.jsonl` only yields `x.containers` with every session and
   `x.surefire.reason`; storage entries are deduplicated;
7. `client logs` writes the stubbed events;
8. `maven.config` is written under a 1,024 limit, excluded from the patch, absent under 65,536; the
   integration brief names `-pl ... -amd` and `IntegrationReport` has `build_scope`;
9. the two `efs` shapes (the implied clone destination, `-Dmaven.repo.local` inside a `MAVEN_OPTS`
   assignment) are refused;
10. `image_cleanup.plan` never lists a kept tag, `aa-*:2026-09` or `node:24-bookworm`;
11. `.sdd/DESIGN.md` holds the Decision the test names.

Fixtures are the feature's own tests', imported where they export them (`tests/unit/
test_local_tree_members.py`, `test_arm_cache_local.py`, `test_flow_facts_agentcore_record.py`,
`test_agentcore_client_logs.py`, `test_efs_guard.py`, `test_image_cleanup.py`,
`tests/harness/test_harness_local_work.py`); nothing here calls AWS.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from autonomous_agent.config import BACKEND_AGENTCORE
from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.guardrails.hooks import efs_violation
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, flow_gantt, multirepo
from autonomous_agent.harness.abx_harness import (
    STORAGE_LOCAL_FIRST,
    STORAGE_MOUNTED,
    choose_storage,
    worktree_for,
)
from autonomous_agent.roles.factory import integration_brief
from extensions.agentcore import agent_server, arm_server, client, image_cleanup, local_tree
from tests.harness.test_flow_facts import X_DIR, synthetic_run
from tests.harness.test_harness_local_work import _META_REQUIRED
from tests.unit.test_agentcore_client_logs import (
    ARN,
    FINISHED,
    GROUP,
    ID,
    STARTED,
    FakeInvoker,
    FakeLogs,
    _event,
)
from tests.unit.test_arm_cache_local import _launch_file, _mirror, _probe_argv, _snapshot
from tests.unit.test_efs_guard import ALLOWED, EFS
from tests.unit.test_flow_facts_agentcore_record import (
    BUSINESS,
    PREFLIGHT,
    _agentcore_run,
    _jsonl,
)
from tests.unit.test_image_cleanup import IMAGES_LINES, PINNED
from tests.unit.test_local_tree_members import _estate, _git, _members, _two_repo_patch

ROOT = Path(__file__).resolve().parents[2]
#: The Decision as `.sdd/DESIGN.md` holds it.
DECISION_PHRASE = "replaces WP 6 step 2"
DECISION_STAMP = "| 05/11/2026 18:38 |"
FORK_LINE = "-Dmaven.compiler.fork=true\n"
SERVICES = ["alpha", "beta"]


def _work_root(path: Path) -> local_tree.WorkRoot:
    path.mkdir(parents=True, exist_ok=True)
    return local_tree.WorkRoot(
        path=path, fstype="xfs", free_bytes=20 * 1024**3, total_bytes=40 * 1024**3, reason=""
    )


def _maven_tree(tmp_path: Path) -> tuple[Path, str]:
    """A one-commit repository with a root `pom.xml`, materialised at `tmp_path/tree`; `(tree, base)`."""
    source = tmp_path / "source"
    source.mkdir(parents=True)
    _git("init", "-q", "-b", "main", cwd=source)
    (source / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    (source / "src").mkdir()
    (source / "src" / "A.java").write_text("class A {}\n", encoding="utf-8")
    _git("add", "-A", cwd=source)
    _git("commit", "-q", "-m", "pin", cwd=source)
    pin = _git("rev-parse", "HEAD", cwd=source).strip()
    tree = tmp_path / "tree"
    report = local_tree.materialise(local_tree.TreeOrigin(str(source), pin), tree)
    return tree, report.base


def test_exit_criteria_local_first_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # --- 1. a members origin round-trips; the single-tree JSON is byte-identical ---------------------
    members = (
        local_tree.Member("alpha", "alpha", "/bare/alpha.git", "a" * 40, True),
        local_tree.Member("beta", "scratch/beta", "/bare/beta.git", "b" * 40, False),
    )
    origin = local_tree.TreeOrigin("/bare/alpha.git", "a" * 40, ("p1",), members)
    document = origin.to_json()
    assert [m["repo"] for m in document["members"]] == ["alpha", "beta"], "criterion 1"
    assert local_tree.TreeOrigin.from_json(document) == origin, "criterion 1: round trip"
    assert local_tree.TreeOrigin.from_json(json.loads(json.dumps(document))) == origin
    single = local_tree.TreeOrigin("s", "p", ("p1",))
    assert single.members == ()
    assert single.to_json() == {
        "source": "s",
        "pin": "p",
        "patches": ["p1"],
    }, "criterion 1: no `members` key on a single tree"
    assert local_tree.TreeOrigin.from_json({"source": "s", "pin": "p"}).members == ()

    # --- 2. materialise two members + a two-repository patch; multi_patch == collect ----------------
    c2 = tmp_path / "c2"
    c2.mkdir()
    bare, pins = _estate(c2)
    estate_members = _members(bare, pins)
    plain = c2 / "plain"
    before = local_tree.materialise(
        local_tree.TreeOrigin(str(bare / "alpha.git"), pins["alpha"], (), estate_members), plain
    )
    # Before any change: the start clone alone, both figures empty and byte-equal.
    assert before.bases == {"alpha": pins["alpha"]}
    ours = local_tree.multi_patch(plain, estate_members, before.bases)
    theirs = multirepo.collect(plain / "alpha", plain / "scratch", SERVICES)[0]
    assert ours == theirs == "", "criterion 2: multi_patch equals collect before any change"
    patch = c2 / "story.patch"
    patch.write_text(_two_repo_patch(), encoding="utf-8")
    root = c2 / "work" / "tree"
    report = local_tree.materialise(
        local_tree.TreeOrigin(
            str(bare / "alpha.git"), pins["alpha"], (str(patch),), estate_members
        ),
        root,
    )
    assert (root / "alpha" / "src" / "a.py").read_text(encoding="utf-8") == "print('alpha2')\n"
    assert (root / "scratch" / "beta" / "new.txt").read_text(encoding="utf-8") == "hello\n"
    assert sorted(report.bases) == ["alpha", "beta"], "criterion 2: bases per repository"
    for repo, dest in (("alpha", "alpha"), ("beta", "scratch/beta")):
        assert report.bases[repo] == _git("rev-parse", "HEAD", cwd=root / dest).strip()
        assert report.bases[repo] != pins[repo], "one local commit per changed member"
    assert report.base == report.bases["alpha"]
    assert report.patches[0]["applied"] is True
    assert report.patches[0]["repos"] == {"alpha": True, "beta": True}
    assert local_tree.repos_of(local_tree.multi_patch(root, estate_members, report.bases)) == []
    # On the unpatched tree (bases = pins, as `collect` reads them) a session's own edits across the
    # start clone and a peer it cloned itself keep the two figures byte-equal.
    _git("clone", "-q", str(bare / "beta.git"), str(plain / "scratch" / "beta"), cwd=c2)
    (plain / "alpha" / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")
    (plain / "scratch" / "beta" / "notes.txt").write_text("no newline", encoding="utf-8")
    (plain / "alpha" / local_tree.BUILD_LOCK_FILE).write_text("lock\n", encoding="utf-8")
    ours = local_tree.multi_patch(plain, estate_members, before.bases)
    assert ours == multirepo.collect(plain / "alpha", plain / "scratch", SERVICES)[0]
    assert local_tree.repos_of(ours) == ["alpha", "beta"]
    assert local_tree.BUILD_LOCK_FILE not in ours
    assert multirepo.members_of(bare, SERVICES, "alpha") == [m.to_json() for m in estate_members]

    # --- 3. land_multi clones the missing member, then applies -------------------------------------
    c3 = tmp_path / "c3"
    c3.mkdir()
    bare3, pins3 = _estate(c3)
    members3 = _members(bare3, pins3)
    root3 = c3 / "root"
    local_tree.materialise(
        local_tree.TreeOrigin(str(bare3 / "alpha.git"), pins3["alpha"], (), members3), root3
    )
    assert not (root3 / "scratch" / "beta").exists()
    landed = local_tree.land_multi(root3, members3, _two_repo_patch())
    assert [(r["repo"], r["applied"], r["cloned"]) for r in landed] == [
        ("alpha", True, False),
        ("beta", True, True),
    ], "criterion 3"
    assert (root3 / "scratch" / "beta" / "new.txt").read_text(encoding="utf-8") == "hello\n"
    assert _git("rev-parse", "HEAD", cwd=root3 / "scratch" / "beta").strip() == pins3["beta"]

    # --- 4. choose_storage local-first for multirepo on agentcore; run-meta worktrees.x -------------
    c4 = tmp_path / "c4"
    work = _work_root(c4 / "injected-work-root")
    storage = choose_storage(BACKEND_AGENTCORE, "multirepo", {}, chooser=lambda _env: work)
    assert storage.policy == STORAGE_LOCAL_FIRST and storage.local_work == work, "criterion 4"
    assert storage.reason != "multirepo layout", "the layout reason is retired"
    docker = choose_storage("docker", "multirepo", {}, chooser=lambda _e: pytest.fail("probed"))
    assert docker.policy == STORAGE_MOUNTED and docker.reason == "docker backend"
    run = synthetic_run(c4)
    worktrees = {
        arm: str(worktree_for(run, arm, 1, storage, layout="multirepo")) for arm in ("a", "b", "x")
    }
    abx_benchmark._write_run_meta(
        run,
        **{**_META_REQUIRED, "layout": "multirepo", "arms": ("a", "b", "x")},
        backend=BACKEND_AGENTCORE,
        storage=storage,
        worktrees=worktrees,
    )
    meta = json.loads((run / "run-meta.json").read_text(encoding="utf-8"))
    assert meta["storage_policy"] == "local-first" and meta["layout"] == "multirepo"
    assert meta["local_work"]["path"] == str(work.path)
    assert meta["worktrees"]["x"] == str(
        work.path / run.name / "wt-x-1"
    ), "criterion 4: worktrees.x"
    for arm in ("a", "b", "x"):
        assert Path(meta["worktrees"][arm]).is_relative_to(
            work.path
        ), "every arm under the work root"

    # --- 5. the arm server: the cache placeholder substituted, the snapshot chained ------------------
    c5 = tmp_path / "c5"
    source, pin = _mirror(c5)
    snapshot = _snapshot(c5)
    arm_work = c5 / "work"
    cache_placeholder_run = c5 / "aa" / "runs"
    launch_name = "benchmark-train-ticket-2-card-shortfall-05112026T1843"
    run_dir = cache_placeholder_run / launch_name
    cache_placeholder = str(run_dir / "cache-a-1")
    aa_root, launch_file, run_dir = _launch_file(
        c5,
        _probe_argv(run_dir, cache_placeholder),
        env={
            "MAVEN_ARGS": f"-Dmaven.repo.local={cache_placeholder}/m2/repository",
            "NPM_CONFIG_CACHE": f"{cache_placeholder}/npm",
            "GOMODCACHE": f"{cache_placeholder}/go",
        },
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(run_dir / "wt-a-1"),
        diff_path=str(run_dir / "diff-a-1.patch"),
        cache={"placeholder": cache_placeholder, "snapshot": str(snapshot)},
    )
    launch = arm_server.read_launch_file(launch_file, root=aa_root)
    assert launch.cache == {"placeholder": cache_placeholder, "snapshot": str(snapshot)}
    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(arm_work)}, clock=lambda: 1.0
    )
    assert record["status"] == "exited" and record["returncode"] == 0, record["stderr_tail"]
    local_cache = arm_work / launch.launch_id / "cache"
    assert record["cache"]["how"] == "chained" and Path(record["cache"]["path"]) == local_cache
    maven = shlex.split((run_dir / "maven.txt").read_text(encoding="utf-8"))
    assert maven[0] == f"-Dmaven.repo.local={local_cache}/m2/repository", "criterion 5: substituted"
    assert maven[-1] == f"-Dmaven.repo.local.tail={snapshot}/m2/repository", "criterion 5: chained"
    assert (run_dir / "npm.txt").read_text(encoding="utf-8") == f"{local_cache}/npm"
    assert (run_dir / "arg.txt").read_text(encoding="utf-8") == f"{local_cache}/go"
    assert not Path(
        cache_placeholder
    ).exists(), "criterion 5: nothing created at the EFS placeholder"
    exit_record = json.loads(launch.exit_file.read_text(encoding="utf-8"))
    assert isinstance(exit_record["cache_seeded_s"], float), "criterion 5: cache_seeded_s"
    assert exit_record["cache_seeded_s"] == record["cache_seeded_s"] >= 0.0
    assert record["cache"]["snapshot"] == str(snapshot), "the record names the chained snapshot"

    # --- 6. flow_facts on launches.jsonl only: every session, the surefire reason, dedupe ------------
    c6 = tmp_path / "c6"
    c6.mkdir()
    agentcore_run = _agentcore_run(c6)
    x_dir = agentcore_run / "aa-runs" / X_DIR
    assert not (x_dir / "containers.jsonl").exists() and (x_dir / "launches.jsonl").is_file()
    materialised = {
        "node": "efs",
        "phase": "materialised",
        "role": "developer[S-1]",
        "path": "/home/agent/.cache/aa-work/run/child-S-1-1",
        "files": 4_812,
        "seconds": 6.4,
        "patches": [],
    }
    _jsonl(x_dir / "agents" / "child-S-1-1" / "trace.jsonl", [materialised])
    _jsonl(
        x_dir / "trace.jsonl",
        [{**materialised, "bytes": 91_234_567, "maven_config": "forked compiler, fd limit 1024"}],
    )
    facts = flow_facts.collect(agentcore_run)
    json.dumps(facts, default=str)
    containers = facts["x"]["containers"]
    assert set(containers) == {PREFLIGHT, BUSINESS}, "criterion 6: every session"
    assert all(c["source"] == "launches.jsonl" for c in containers.values())
    assert all(c["session_id"] and c["runtime_arn"] for c in containers.values())
    assert flow_gantt.container_source(containers) == "launches.jsonl"
    assert facts["x"]["surefire"]["reason"] == flow_facts.SUREFIRE_LOCAL_FIRST_REASON
    assert (
        facts["x"]["surefire"]["reason"] == "no wt-x-1 under the run directory (local-first tree)"
    )
    entries = facts["x"]["storage"]["materialised"]
    assert len(entries) == 1, "criterion 6: the tailed copy is one entry"
    assert entries[0]["bytes"] == 91_234_567
    assert entries[0]["maven_config"] == "forked compiler, fd limit 1024"

    # --- 7. client logs writes the stubbed events ---------------------------------------------------
    c7 = tmp_path / "c7"
    c7.mkdir()
    started_ms = int(STARTED * 1000)
    otel_record = {"body": "developer[S-1] node/started", "attributes": {"aa.invocation_id": ID}}
    logs = FakeLogs(
        [
            [_event(started_ms + 1_000, "harness: lorekeeper ok")],
            [
                _event(started_ms + 2_000, "two"),
                _event(started_ms + 2_500, json.dumps(otel_record), stream="otel-rt-logs"),
            ],
        ]
    )
    out_file, otel_file = c7 / "agentcore-orchestrator.log", c7 / f"agentcore-otel-{ID}.jsonl"
    lines: list[str] = []
    code = client.main(
        [
            "logs",
            "--invocation-id",
            ID,
            "--out",
            str(out_file),
            "--otel",
            str(otel_file),
            "--runtime-arn",
            ARN,
        ],
        invoker=FakeInvoker({"started_at": STARTED, "finished_at": FINISHED}),
        logs_client=logs,
        out=lines.append,
        env={},
        now=lambda: FINISHED + 10_000.0,
    )
    assert code == client.EXIT_OK, "criterion 7"
    # The harness-only file's line sits between the two.
    assert lines == [
        ID,
        f"logs: 2 events → {out_file}",
        f"logs: 2 harness lines → {client.harness_log_path(out_file, ID)}",
        f"otel: 1 records → {otel_file}",
    ]
    written = out_file.read_text(encoding="utf-8").splitlines()
    assert len(written) == 2 and written[0].endswith(" harness: lorekeeper ok")
    assert written[1].endswith(" two")
    assert [json.loads(ln) for ln in otel_file.read_text(encoding="utf-8").splitlines()] == [
        otel_record
    ]
    # Two pages by the id pattern, then two over the invocation's own stream.
    assert len(logs.filter_calls) == 4 and logs.filter_calls[0]["logGroupName"] == GROUP
    assert all("logStreamNames" in call for call in logs.filter_calls[2:])
    assert logs.filter_calls[1]["nextToken"] == "page-1", "criterion 7: paginated"
    assert capsys.readouterr().err == ""

    # --- 8. maven.config under 1,024 / absent under 65,536 / out of the patch; the scoped brief ----
    c8 = tmp_path / "c8"
    tree, base = _maven_tree(c8 / "low")
    assert agent_server.FORK_COMPILER_FD_LIMIT == 4096
    assert agent_server.write_maven_config(tree, 1024) == "forked compiler, fd limit 1024"
    assert (tree / local_tree.MAVEN_CONFIG_FILE).read_text(encoding="utf-8") == FORK_LINE
    (tree / "src" / "A.java").write_text("class A { int x; }\n", encoding="utf-8")
    published = local_tree.tree_patch(tree, base)
    assert "maven.config" not in published and "maven.compiler.fork" not in published
    assert local_tree.touched_paths(published) == ["src/A.java"], "criterion 8: excluded"
    assert local_tree.MAVEN_CONFIG_FILE in local_tree.SESSION_FILES
    high, _ = _maven_tree(c8 / "high")
    assert agent_server.write_maven_config(high, 65536) is None, "criterion 8: absent under 65,536"
    assert not (high / ".mvn").exists()
    brief = integration_brief()
    assert "mvn -o -fae -pl <changed modules> -amd test" in brief, "criterion 8: the scoped run"
    assert "`build_scope`" in brief
    fields = IntegrationReport.model_fields
    assert "build_scope" in fields and "whole_tree_runs" in fields, "criterion 8: IntegrationReport"
    scoped = IntegrationReport(
        build_ok=True,
        tests_passed=1,
        tests_failed=0,
        status_markdown="ok",
        build_scope="-pl a,b -amd: the two changed modules and their dependents",
        whole_tree_runs=0,
    )
    assert scoped.build_scope is not None and scoped.build_scope.startswith("-pl a,b -amd")
    assert (
        IntegrationReport.model_validate(
            {"build_ok": True, "tests_passed": 1, "tests_failed": 0, "status_markdown": "ok"}
        ).build_scope
        is None
    ), "older reports still load"

    # --- 9. the two efs shapes refused --------------------------------------------------------------
    for command, operand in {
        "cd /mnt/aa/runs/x/wt && git clone /mnt/aa/corpora/foo.git": "/mnt/aa/runs/x/wt/foo",
        "MAVEN_OPTS=-Dmaven.repo.local=/mnt/aa/corpora/.m2 mvn test": "/mnt/aa/corpora/.m2",
        'export MAVEN_ARGS="-Dmaven.repo.local=/mnt/aa/x"': "/mnt/aa/x",
    }.items():
        why = efs_violation(command, efs_root=EFS, allowed=ALLOWED)
        assert why is not None and "`efs`" in why, f"criterion 9: {command}"
        assert f"writes {operand} under /mnt/aa" in why, command
    for admitted in (
        "cd /tmp && git clone /mnt/aa/corpora/foo.git",
        "MAVEN_OPTS=-Dmaven.repo.local.tail=/mnt/aa/corpora/.m2 mvn test",
    ):
        assert efs_violation(admitted, efs_root=EFS, allowed=ALLOWED) is None, admitted

    # --- 10. image_cleanup.plan: never a kept tag, aa-*:2026-09 or node:24-bookworm ----------------
    cleanup = image_cleanup.plan(IMAGES_LINES, keep=["2026-11-868b1d8"])
    assert cleanup.delete, "criterion 10: superseded tags are listed"
    assert not [t for t in cleanup.delete if t.endswith(":2026-11-868b1d8")], "a kept tag"
    for pinned in PINNED:
        assert pinned not in cleanup.delete and pinned in cleanup.skipped, pinned
    assert "node:24-bookworm" in PINNED and "aa-base:2026-09" in PINNED
    assert "aa-agentcore-architect:latest" in cleanup.skipped
    empty_keep = image_cleanup.plan(IMAGES_LINES, keep=[])
    assert not [t for t in empty_keep.delete if t in PINNED]
    assert sorted(cleanup.delete + cleanup.kept + cleanup.skipped) == sorted(
        ln for ln in IMAGES_LINES if ln
    )

    # --- 11. the Decision ---------------------------------------------------------------------------
    design_doc = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    assert DECISION_PHRASE in design_doc, "criterion 11"
    rows = [
        line
        for line in design_doc.splitlines()
        if line.startswith(DECISION_STAMP) and DECISION_PHRASE in line
    ]
    assert len(rows) == 1, "criterion 11: one WP 6 replacement Decision"
    (decision,) = rows
    for fact in ("train-ticket-2-card-shortfall", "mojaloop-2-binding-price", "concurrent"):
        assert fact in decision, f"criterion 11: the Decision names {fact}"
