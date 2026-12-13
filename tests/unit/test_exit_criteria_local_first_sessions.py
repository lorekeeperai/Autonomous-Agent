"""End-to-end test of local-first sessions on AgentCore.

One test, seven numbered assertion groups:

1. `materialise` on a fixture repository at a pin with two patches, one of which does not apply,
   yields pin + the applying patch, a base commit, and a report naming the failed patch;
2. `tree_patch(tree, base)` equals `corpus.capture_diff(tree, base)` byte for byte on a tree with a
   modified, an added, an untracked and a lock file;
3. `agent_server._start` with `origin` for a child: `/workspace` is the local tree by inode,
   `run_agent` received it, `story.patch` is in the agent directory, the tree is removed, the trace
   holds `efs/materialised` + `efs/published`; the test preflight's publish is `discarded`; without
   `origin` the session runs in the EFS workspace and publishes no patch;
4. the dispatcher's payload carries `origin` whose patches are the origin's followed by the landed
   ones in order, and a landed patch changes `ledger["workspace"]`; a non-applying patch yields
   `efs/landed` with `applied: false` - driven by a fake session client whose "session" materialises
   the payload's origin with `local_tree.materialise`, writes a change and publishes `story.patch`
   the way the server does;
5. the Guardrail refuses the four `efs` shapes with `rule: "efs"` and admits a write under `shared/`;
6. `run-meta.json` of a synthetic agentcore mono run carries `storage_policy: local-first` and
   `worktrees.x` under the injected work root, `flow_facts` renders `x.storage`;
7. `.sdd/DESIGN.md` holds the storage-policy Decision.

Fixtures and helpers are imported where the other tests export them
(`tests/unit/test_local_tree.py`, `test_agent_server_origin.py`, `test_dispatcher_origin.py`,
`test_efs_guard.py`, `tests/harness/test_harness_local_work.py`, `test_flow_facts.py`).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import BACKEND_AGENTCORE
from autonomous_agent.guardrails.hooks import (
    DEFAULT_EFS_ROOT,
    RULE_EFS,
    GuardrailViolation,
    efs_violation,
)
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus, flow_facts
from autonomous_agent.harness.abx_harness import (
    STORAGE_LOCAL_FIRST,
    choose_storage,
    planned_worktrees,
)
from autonomous_agent.ledger import read_trace
from extensions.agentcore import constants, local_tree
from extensions.agentcore.dispatcher import LEDGER_ORIGIN_KEY
from tests.harness.test_flow_facts import synthetic_run
from tests.harness.test_harness_local_work import (
    _META_REQUIRED,
    _ROOMY,
    _stub_harness,
    _trial,
)
from tests.harness.test_harness_local_work import _repo as _corpus_fixture
from tests.unit.test_agent_server_origin import (
    CHILD_IDENTITY,
    PREFLIGHT_IDENTITY,
    RUN_ID,
    _events,
    _launch,
    _no_memory_sink_leaks,  # noqa: F401 - the autouse fixture of the server tests, registered here
    _trace,
)
from tests.unit.test_agentcore_dispatcher import FakeSession, FakeSessionClient, _dispatcher
from tests.unit.test_dispatcher_origin import _payload_of, _story_patch
from tests.unit.test_efs_guard import ADMITTED, ALLOWED, EFS, REFUSED, _integration, _ledger
from tests.unit.test_local_tree import _git, _repo

ROOT = Path(__file__).resolve().parents[2]
#: The sentence the storage-policy Decision is recognised by.
DECISION_STAMP = "| 05/11/2026 "
DECISION_PHRASE = "local-first, publish at the end, never code on EFS"
BAD_PATCH = (
    "diff --git a/missing.txt b/missing.txt\n"
    "--- a/missing.txt\n"
    "+++ b/missing.txt\n"
    "@@ -1 +1 @@\n"
    "-old\n"
    "+new\n"
)


# --- helpers for group 4: a session that builds the way the server does ---------------------------


class MaterialisingSession(FakeSession):
    """A fake session that, like `agent_server._start`, materialises the payload's `origin` on a
    local work root, writes its story's change there and publishes `tree_patch(tree, base)` as
    `story.patch`; `change=None` publishes a hand-written patch instead (a non-applying one for the
    failure path), `change=""` publishes nothing (the preflight)."""

    def __init__(self, payload: Mapping[str, Any], work_root: Path, change: str | None) -> None:
        super().__init__()
        self.payload = dict(payload)
        self.work_root = work_root
        self.change = change
        self.materialised: local_tree.MaterialiseReport | None = None


class MaterialisingClient(FakeSessionClient):
    """`FakeSessionClient` whose sessions build locally from `origin` and publish before finishing."""

    def __init__(self, work_root: Path, changes: Mapping[str, str | None]) -> None:
        self.made: list[MaterialisingSession] = []

        def make(_sid: str, payload: Mapping[str, Any]) -> MaterialisingSession:
            session = MaterialisingSession(payload, work_root, changes.get(payload["label"], ""))
            self.made.append(session)
            return session

        super().__init__(make)

    def session_for(self, label: str) -> MaterialisingSession:
        (session,) = [s for s in self.made if s.payload["label"] == label]
        return session

    def _play(self, session_id: str, session: FakeSession, agent_dir: Path) -> None:
        assert isinstance(session, MaterialisingSession)
        origin = session.payload.get("origin")
        if origin is not None and session.change != "":
            tree = session.work_root / RUN_ID / agent_dir.name
            report = local_tree.materialise(local_tree.TreeOrigin.from_json(origin), tree)
            session.materialised = report
            if session.change is None:
                (agent_dir / constants.STORY_PATCH).write_text(BAD_PATCH, encoding="utf-8")
            else:
                name = session.payload["story"] or "integration"
                (tree / f"{name}.txt").write_text(session.change, encoding="utf-8")
                local_tree.publish_patch(tree, report.base, agent_dir / constants.STORY_PATCH)
            local_tree.remove_tree(tree)
        super()._play(session_id, session, agent_dir)


def _landed_events(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)  # type: ignore[arg-type]
        if e.get("node") == constants.EFS_NODE and e.get("phase") == constants.PHASE_LANDED
    ]


def test_exit_criteria_local_first_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. materialise: the pin, the applying patch, a base commit, the failed patch named ---------
    source, pin = _repo(tmp_path / "c1" / "source")
    (source / "later.txt").write_text("after the pin\n", encoding="utf-8")
    _git("add", "-A", cwd=source)
    _git("commit", "-q", "-m", "third", cwd=source)
    scratch = tmp_path / "c1" / "scratch"
    local_tree.materialise(local_tree.TreeOrigin(str(source), pin), scratch)
    (scratch / "src" / "a.py").write_text("print('patched')\n", encoding="utf-8")
    good = tmp_path / "c1" / "good.patch"
    good.write_text(local_tree.tree_patch(scratch, pin), encoding="utf-8")
    bad = tmp_path / "c1" / "bad.patch"
    bad.write_text(BAD_PATCH, encoding="utf-8")
    tree = tmp_path / "c1" / "work" / "tree"
    report = local_tree.materialise(
        local_tree.TreeOrigin(str(source), pin, (str(good), str(bad))), tree
    )
    assert (tree / "src" / "a.py").read_text(encoding="utf-8") == "print('patched')\n"
    assert (tree / "src" / "b.py").is_file(), "criterion 1: the pin's files"
    assert not (tree / "later.txt").exists(), "criterion 1: the pin, not HEAD"
    assert not (tree / "missing.txt").exists()
    assert [(p["path"], p["applied"]) for p in report.patches] == [
        (str(good), True),
        (str(bad), False),
    ]
    assert "missing.txt" in report.patches[1]["error"], "criterion 1: the failed patch is named"
    assert len(report.base) == 40 and report.base != pin, "criterion 1: a base commit"
    assert _git("rev-parse", "HEAD", cwd=tree).strip() == report.base
    assert _git("status", "--porcelain", "-uall", cwd=tree) == ""
    assert local_tree.tree_patch(tree, report.base) == "", "the session's own change starts empty"

    # --- 2. tree_patch byte-equal to capture_diff: modified, added, untracked, lock ------------------
    (tree / "src" / "a.py").write_text("print('modified')\n", encoding="utf-8")
    (tree / "src" / "added.py").write_text("added\n", encoding="utf-8")
    _git("add", "src/added.py", cwd=tree)
    (tree / "notes.txt").write_text("untracked, no newline", encoding="utf-8")
    (tree / local_tree.BUILD_LOCK_FILE).write_text("lock\n", encoding="utf-8")
    ours = local_tree.tree_patch(tree, report.base)
    assert ours == corpus.capture_diff(tree, report.base), "criterion 2"
    assert all(name in ours for name in ("src/a.py", "src/added.py", "notes.txt"))
    assert f"a/{local_tree.BUILD_LOCK_FILE} " not in ours, "the root lock is skipped"
    assert local_tree.touched_paths(ours) == ["notes.txt", "src/a.py", "src/added.py"]

    # --- 3. agent_server._start with origin: the child, the preflight, and without origin ------------
    answer, agent_dir, efs_workspace, work_root, fake, _ = _launch(tmp_path / "c3", CHILD_IDENTITY)
    assert answer["accepted"] is True, answer
    local = work_root / RUN_ID / agent_dir.name
    (call,) = fake.calls
    assert Path(call["workspace"]) == local, "criterion 3: run_agent received the local tree"
    assert fake.samefile is True, "criterion 3: /workspace is the local tree by inode"
    assert not (efs_workspace / "story.txt").exists(), "nothing written on the EFS workspace"
    patch = (agent_dir / constants.STORY_PATCH).read_text(encoding="utf-8")
    assert "+++ b/story.txt" in patch and "+print('changed')" in patch
    assert not local.exists(), "criterion 3: the tree is removed"
    (materialised,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED)
    (published,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED)
    assert (
        materialised["path"] == str(local) and materialised["base"] == materialised["origin"]["pin"]
    )
    assert published["how"] == constants.PUBLISH_PATCH and published["removed"] is True
    assert published["destination"] == str(agent_dir / constants.STORY_PATCH)
    (limits,) = _events(agent_dir, "container", "limits")
    assert limits["local_disk"]["path"] == str(work_root)
    with_origin = [(r["node"], r["phase"]) for r in _trace(agent_dir)]
    assert with_origin == [
        ("container", "workspace_linked"),
        ("container", "limits"),
        ("efs", "materialised"),
        ("efs", "published"),
    ]
    # The test preflight: materialised, built, nothing published.
    answer, preflight_dir, _, preflight_root, fake, _ = _launch(
        tmp_path / "c3p", PREFLIGHT_IDENTITY
    )
    assert answer["accepted"] is True and fake.samefile is True
    (discarded,) = _events(preflight_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED)
    assert discarded["how"] == constants.PUBLISH_DISCARDED, "criterion 3: the preflight discards"
    assert discarded["files"] == 0 and discarded["bytes"] == 0 and discarded["removed"] is True
    assert not (preflight_dir / constants.STORY_PATCH).exists()
    assert not (preflight_root / RUN_ID / preflight_dir.name).exists()
    # Without origin: the EFS workspace, no chooser, no patch.
    answer, plain_dir, plain_workspace, plain_root, fake, _ = _launch(
        tmp_path / "c3n",
        CHILD_IDENTITY,
        with_origin=False,
        chooser=lambda _env: pytest.fail("the chooser is not consulted without an origin"),
    )
    assert answer["accepted"] is True, answer
    assert Path(fake.calls[0]["workspace"]) == plain_workspace.resolve()
    assert (plain_workspace / "story.txt").is_file()
    assert [(r["node"], r["phase"]) for r in _trace(plain_dir)] == [
        ("container", "workspace_linked"),
        ("container", "limits"),
    ], "criterion 3: without origin the event sequence is today's"
    assert not plain_root.exists() and not (plain_dir / constants.STORY_PATCH).exists()
    assert "local_disk" not in _events(plain_dir, "container", "limits")[0]

    # --- 4. the dispatcher: origin out (origin patches, then landed in order), patches landed back ----
    c4 = tmp_path / "c4"
    corpus_root, corpus_pin = _repo(c4 / "corpus")
    # The overlay's origin patch: the orchestrator's tree is pin + overlay, as `run_trial` cuts it.
    overlay = c4 / "overlay"
    local_tree.materialise(local_tree.TreeOrigin(str(corpus_root), corpus_pin), overlay)
    (overlay / "README.md").write_text("# fixture\noverlay\n", encoding="utf-8")
    origin_patch = c4 / "origin-x-1.patch"
    origin_patch.write_text(local_tree.tree_patch(overlay, corpus_pin), encoding="utf-8")
    client = MaterialisingClient(
        c4 / "sessions-work",
        {
            "developer[S-1]": "the first story\n",
            "developer[S-2]": "the second story\n",
            "developer[S-3]": None,  # publishes a patch that does not apply
            "developer[integration]": "the integration pass\n",
        },
    )
    d, ledger = _dispatcher(c4, client)
    origin = {"source": str(corpus_root), "pin": corpus_pin, "patches": [str(origin_patch)]}
    ledger[LEDGER_ORIGIN_KEY] = dict(origin)
    workspace = Path(ledger["workspace"])
    local_tree.materialise(
        local_tree.TreeOrigin(str(corpus_root), corpus_pin, (str(origin_patch),)), workspace
    )
    assert d.landed == []
    asyncio.run(d.build_child("S-1").invoke_async("build S-1"))
    first = _payload_of(client, "developer[S-1]")
    assert first["origin"] == origin, "criterion 4: the first child starts from pin + origin patch"
    s1 = _story_patch(ledger, "S-1")
    assert d.landed == [s1]
    assert (workspace / "S-1.txt").read_text(
        encoding="utf-8"
    ) == "the first story\n", "criterion 4: a landed patch changes ledger['workspace']"
    asyncio.run(d.build_child("S-2").invoke_async("build S-2"))
    second = _payload_of(client, "developer[S-2]")
    assert second["origin"]["patches"] == [
        str(origin_patch),
        s1,
    ], "criterion 4: origin, then landed"
    s2 = _story_patch(ledger, "S-2")
    assert d.landed == [s1, s2]
    assert (workspace / "S-2.txt").is_file() and (workspace / "S-1.txt").is_file()
    # The second session's tree was the pin + the overlay + S-1's change: it saw the dependency.
    s2_session = client.session_for("developer[S-2]")
    assert s2_session.materialised is not None
    assert [p["applied"] for p in s2_session.materialised.patches] == [True, True]
    asyncio.run(d.build_child("S-3").invoke_async("build S-3"))
    asyncio.run(d.integration_agent().invoke_async("integrate"))
    integration = _payload_of(client, "developer[integration]")
    assert integration["origin"]["patches"] == [str(origin_patch), s1, s2], "S-3 never landed"
    assert (workspace / "integration.txt").is_file(), "the integration pass's delta landed too"
    events = _landed_events(ledger)
    assert [(e["story"], e["applied"]) for e in events[:3]] == [
        ("S-1", True),
        ("S-2", True),
        ("S-3", False),
    ], "criterion 4: a non-applying patch is efs/landed with applied: false"
    assert "missing.txt" in events[2]["error"], "git's own reason travels on the event"
    assert events[2]["patch"] == _story_patch(ledger, "S-3")
    assert events[3]["role"] == "developer[integration]" and events[3]["applied"] is True
    assert (workspace / "README.md").read_text(encoding="utf-8") == "# fixture\noverlay\n"
    assert (
        local_tree.tree_patch(workspace, corpus_pin).count("diff --git") == 4
    ), "overlay + S-1 + S-2 + the integration pass: the orchestrator's tree is the final tree"
    assert ledger[LEDGER_ORIGIN_KEY] == origin, "the ledger's own list is never mutated"
    assert not (c4 / "sessions-work" / RUN_ID).exists() or not any(
        (c4 / "sessions-work" / RUN_ID).iterdir()
    ), "every session removed its tree"

    # --- 5. the Guardrail: the four efs shapes refused with rule efs, a shared/ write admitted -------
    assert DEFAULT_EFS_ROOT == EFS == "/mnt/aa"
    assert len(REFUSED) == 4, "the four recorded shapes"
    (tmp_path / "c5").mkdir()
    guard = _integration(_ledger(tmp_path / "c5", role="developer[integration]"))
    for command, operand in REFUSED.items():
        why = efs_violation(command, efs_root=EFS, allowed=ALLOWED)
        assert why is not None and f"{operand} under /mnt/aa" in why, command
        with pytest.raises(GuardrailViolation) as refusal:
            guard.check_call("sandbox_shell", {"command": command})
        assert refusal.value.rule == RULE_EFS == "efs", command
    shared_write = ADMITTED[0]
    assert "/shared/" in shared_write
    assert efs_violation(shared_write, efs_root=EFS, allowed=ALLOWED) is None
    assert guard.check_call("sandbox_shell", {"command": shared_write}) == {"command": shared_write}
    assert [r.rule for r in guard.refusals] == [], "check_call raises; the hook records softly"

    # --- 6. run-meta of a synthetic agentcore mono run, and flow_facts' x.storage -------------------
    c6 = tmp_path / "c6"
    c6.mkdir()
    fixture_root, fixture_corpus = _corpus_fixture(c6)
    seen = _stub_harness(monkeypatch)
    work = c6 / "injected-work-root"
    env = {local_tree.WORK_ROOT_ENV: str(work)}
    trial, run_dir = _trial(c6, fixture_root, fixture_corpus, env=env)
    assert trial.status == "ok" and trial.artifacts["storage_policy"] == STORAGE_LOCAL_FIRST
    assert seen["worktree"] == work / run_dir.name / "wt-x-1"
    assert seen["backend"] == BACKEND_AGENTCORE
    storage = choose_storage(
        BACKEND_AGENTCORE,
        "mono",
        env,
        chooser=lambda e: local_tree.choose_work_root(e, disk_usage=lambda p: _ROOMY),
    )
    assert storage.policy == STORAGE_LOCAL_FIRST
    run = synthetic_run(c6)
    abx_benchmark._write_run_meta(
        run,
        **_META_REQUIRED,
        backend=BACKEND_AGENTCORE,
        storage=storage,
        worktrees=planned_worktrees(run_dir, ["x"], storage),
    )
    meta = json.loads((run / "run-meta.json").read_text(encoding="utf-8"))
    assert meta["storage_policy"] == "local-first", "criterion 6"
    assert meta["local_work"]["path"] == str(work)
    assert meta["worktrees"]["x"] == str(work / run_dir.name / "wt-x-1"), "criterion 6: worktrees.x"
    assert meta["worktrees"]["x"] == trial.artifacts["worktree_path"], "planned = used"
    assert Path(meta["worktrees"]["x"]).is_relative_to(work)
    facts = flow_facts.collect(run)
    json.dumps(facts, default=str)
    rendered = facts["x"]["storage"]
    assert rendered["policy"] == "local-first", "criterion 6: flow_facts renders x.storage"
    assert rendered["local_work"]["path"] == str(work)
    assert set(rendered) >= {
        "policy",
        "reason",
        "local_work",
        "materialised",
        "published",
        "landed",
    }
    assert rendered["efs_refusals"] == 0

    # --- 7. The Decision ---------------------------------------------------------------------------
    design_doc = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    rows = [
        line
        for line in design_doc.splitlines()
        if line.startswith(DECISION_STAMP) and DECISION_PHRASE in line
    ]
    assert len(rows) == 1, "criterion 7: one storage-policy Decision"
    (decision,) = rows
    assert decision.startswith("| 05/11/2026 14:02 |")
    assert "R1 of *Local-first sessions on AgentCore*" in decision
    for fact in ("275,340 files / 5.5 GB", "27,116 files / 521 MB", "465 files / 9.4 MB"):
        assert fact in decision, f"criterion 7: the 'before' tally names {fact}"
    assert "Guardrail rule `efs`" in decision and "226,986 NFS calls" in decision
