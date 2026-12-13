"""`AgentCoreDispatcher` - `origin` in the payload, patches landed on the orchestrator's tree.

The fake session client of `test_agentcore_dispatcher` is extended by one behaviour: a session may
write `agents/<id>/story.patch` into its agent directory before it finishes, as the agent server
publishes after a local-first launch. The ledger's `workspace` is a git repository with one
commit, so `git apply` has a tree to land on. No AWS call anywhere in this file.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.agent_protocol import KIND_ROLE
from autonomous_agent.dispatcher import AGENTS_DIR
from autonomous_agent.ledger import read_trace
from extensions.agentcore.constants import EFS_NODE, PHASE_LANDED, STORY_PATCH
from extensions.agentcore.dispatcher import LEDGER_ORIGIN_KEY, AgentCoreDispatcher
from tests.unit.test_agentcore_dispatcher import FakeSession, FakeSessionClient, _dispatcher

ORIGIN = {
    "source": "/mnt/aa/corpora/train-ticket",
    "pin": "0123456789abcdef0123456789abcdef01234567",
    "patches": ["/mnt/aa/runs/run-1/origin-x-1.patch"],
}
NEW_FILE_PATCH = (
    "diff --git a/NEW.txt b/NEW.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/NEW.txt\n"
    "@@ -0,0 +1 @@\n"
    "+added by the child\n"
)
SECOND_FILE_PATCH = NEW_FILE_PATCH.replace("NEW.txt", "SECOND.txt")
BAD_PATCH = (
    "diff --git a/README.md b/README.md\n"
    "--- a/README.md\n"
    "+++ b/README.md\n"
    "@@ -1 +1 @@\n"
    "-a line the file never held\n"
    "+changed\n"
)


class PatchSession(FakeSession):
    """A fake session that publishes `story.patch` (`None` publishes nothing, as the preflight)."""

    def __init__(self, patch: str | None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.patch = patch


class PatchClient(FakeSessionClient):
    """`FakeSessionClient` whose sessions publish the patch `make` gave them before they finish."""

    def _play(self, session_id: str, session: FakeSession, agent_dir: Path) -> None:
        patch = getattr(session, "patch", None)
        if patch is not None:
            (agent_dir / STORY_PATCH).write_text(patch, encoding="utf-8")
        super()._play(session_id, session, agent_dir)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=aa", "-c", "user.email=aa@local", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _repository(ledger: Mapping[str, Any]) -> Path:
    """The ledger's workspace made a repository with one commit."""
    tree = Path(ledger["workspace"])
    tree.mkdir(parents=True, exist_ok=True)
    (tree / "README.md").write_text("hello\n", encoding="utf-8")
    _git(tree, "init", "-q")
    _git(tree, "add", "README.md")
    _git(tree, "commit", "-q", "-m", "pin")
    return tree


def _with_origin(
    tmp_path: Path, patches: Mapping[str, str | None], **kwargs: Any
) -> tuple[AgentCoreDispatcher, dict[str, Any], PatchClient]:
    """A dispatcher whose ledger carries the origin and whose sessions publish `patches[label]`."""
    client = PatchClient(lambda sid, payload: PatchSession(patches.get(payload["label"], None)))
    d, ledger = _dispatcher(tmp_path, client, **kwargs)
    ledger[LEDGER_ORIGIN_KEY] = dict(ORIGIN)
    _repository(ledger)
    return d, ledger, client


def _landed_events(ledger: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)  # type: ignore[arg-type]
        if e.get("node") == EFS_NODE and e.get("phase") == PHASE_LANDED
    ]


def _story_patch(ledger: Mapping[str, Any], story: str, attempt: int = 1) -> str:
    """`agents/child-<story>-<attempt>/story.patch` as the dispatcher names the agent directory."""
    return str(Path(ledger["run_dir"]) / AGENTS_DIR / f"child-{story}-{attempt}" / STORY_PATCH)


def _payload_of(client: FakeSessionClient, label: str) -> dict[str, Any]:
    matches = [p for _, _, p in client.runs() if p["label"] == label]
    assert len(matches) == 1, f"one run payload for {label}: {matches}"
    return matches[0]


def test_a_building_payload_carries_the_origin_and_the_landed_patches_in_order(
    tmp_path: Path,
) -> None:
    d, ledger, client = _with_origin(
        tmp_path, {"developer[S-1]": NEW_FILE_PATCH, "developer[S-2]": SECOND_FILE_PATCH}
    )
    assert d.landed == [], "nothing landed before the first launch"
    asyncio.run(d.build_child("S-1").invoke_async("build S-1"))
    first = _payload_of(client, "developer[S-1]")
    assert first["origin"] == {
        "source": ORIGIN["source"],
        "pin": ORIGIN["pin"],
        "patches": list(ORIGIN["patches"]),
    }, "the first child starts from the pin plus the origin patch alone"
    s1_patch = _story_patch(ledger, "S-1")
    assert d.landed == [s1_patch]
    asyncio.run(d.build_child("S-2").invoke_async("build S-2"))
    second = _payload_of(client, "developer[S-2]")
    assert second["origin"]["patches"] == [*ORIGIN["patches"], s1_patch], "origin, then landed"
    s2_patch = _story_patch(ledger, "S-2")
    assert d.landed == [s1_patch, s2_patch], "landing order is launch order"
    # The integration pass and the preflight build in the workspace too: both carry the origin, the
    # integration pass with every landed patch.
    asyncio.run(d.integration_agent().invoke_async("integrate"))
    asyncio.run(d.preflight_agent().invoke_async("preflight"))
    integration = _payload_of(client, "developer[integration]")
    assert integration["origin"]["patches"] == [*ORIGIN["patches"], s1_patch, s2_patch]
    preflight = _payload_of(client, "developer[test_preflight]")
    assert preflight["origin"]["source"] == ORIGIN["source"]
    assert preflight["origin"]["pin"] == ORIGIN["pin"]
    assert ledger[LEDGER_ORIGIN_KEY] == ORIGIN, "the ledger's own list is never mutated"
    # Beside `origin` the payload is the usual one minus `workspace` (the orchestrator's local tree is
    # never named to a session).
    assert "workspace" not in first
    assert set(first) - {"origin"} == {
        "action",
        "agent_dir",
        "shared",
        "invocation_id",
        "launch_id",
        "label",
        "kind",
        "role",
        "story",
        "job",
        "attempt",
    }
    assert first["story"] == "S-1"


def test_a_non_building_payload_and_a_ledger_without_origin_are_unchanged(tmp_path: Path) -> None:
    # A ledger with the origin: a Business session is handed neither `origin` nor `workspace`
    # (the orchestrator's tree is its own local disk, a path the server's `efs.under` check refuses).
    d, ledger, client = _with_origin(tmp_path, {})
    asyncio.run(d.role_agent("business").invoke_async("requirements"))
    business = _payload_of(client, "business")
    assert "origin" not in business
    assert "workspace" not in business
    agent_dir = Path(ledger["run_dir"]) / AGENTS_DIR / "role-business-1"
    assert business == {
        "action": "run",
        "agent_dir": str(agent_dir),
        "shared": ledger["shared"],
        "invocation_id": d.invocation_id,
        "launch_id": business["launch_id"],
        "label": "business",
        "kind": KIND_ROLE,
        "role": "business",
        "story": None,
        "job": None,
        "attempt": 1,
    }, "byte-identical to today's payload"
    assert _landed_events(ledger) == [], "a Business session lands nothing"
    # A ledger without the key: a child's payload is the usual one and nothing is landed or recorded.
    plain = FakeSessionClient()
    d2, ledger2 = _dispatcher(tmp_path / "plain", plain)
    assert LEDGER_ORIGIN_KEY not in ledger2
    asyncio.run(d2.build_child("S-1").invoke_async("build"))
    child = _payload_of(plain, "developer[S-1]")
    assert "origin" not in child
    assert child["workspace"] == ledger2["workspace"]
    assert set(child) == set(business) | {"workspace"}, "today's keys, the workspace included"
    assert d2.landed == [] and _landed_events(ledger2) == []


def test_a_payload_under_an_origin_never_names_the_orchestrators_workspace(tmp_path: Path) -> None:
    """Under `workspace_origin` no payload - building or not - carries
    `workspace`: the orchestrator's tree is a local path the server would refuse (`reason: path`).
    """
    d, ledger, client = _with_origin(tmp_path, {})
    asyncio.run(d.role_agent("business").invoke_async("requirements"))
    asyncio.run(d.build_child("S-1").invoke_async("build"))
    for label in ("business", "developer[S-1]"):
        payload = _payload_of(client, label)
        assert "workspace" not in payload, label
        assert ledger["workspace"] not in json.dumps(payload), label
    assert "origin" in _payload_of(client, "developer[S-1]")


def test_a_childs_patch_is_landed_on_the_workspace_and_recorded(tmp_path: Path) -> None:
    d, ledger, _client = _with_origin(
        tmp_path, {"developer[S-1]": NEW_FILE_PATCH, "developer[S-2]": ""}
    )
    tree = Path(ledger["workspace"])
    assert not (tree / "NEW.txt").exists()
    asyncio.run(d.build_child("S-1").invoke_async("build"))
    assert (tree / "NEW.txt").read_text(encoding="utf-8") == "added by the child\n"
    assert "NEW.txt" in _git(tree, "status", "--porcelain"), "landed on the working tree"
    patch = _story_patch(ledger, "S-1")
    assert d.landed == [patch]
    events = _landed_events(ledger)
    assert len(events) == 1
    event = events[0]
    assert event["role"] == "developer[S-1]" and event["story"] == "S-1"
    assert event["patch"] == patch
    assert event["applied"] is True and event["files"] == 1
    assert "error" not in event
    # An empty patch is a recorded success that changes nothing and is not re-applied downstream.
    asyncio.run(d.build_child("S-2").invoke_async("build"))
    empty = _landed_events(ledger)[1]
    assert empty["applied"] is True and empty["files"] == 0 and empty["story"] == "S-2"
    assert d.landed == [patch], "an empty patch has nothing for a later session to apply"
    assert _git(tree, "status", "--porcelain").strip() == "?? NEW.txt"


def test_a_missing_or_non_applying_patch_is_a_recorded_failure(tmp_path: Path) -> None:
    d, ledger, _client = _with_origin(
        tmp_path, {"developer[S-1]": None, "developer[S-2]": BAD_PATCH}
    )
    tree = Path(ledger["workspace"])
    asyncio.run(d.build_child("S-1").invoke_async("build"))
    asyncio.run(d.build_child("S-2").invoke_async("build"))
    events = _landed_events(ledger)
    assert [e["story"] for e in events] == ["S-1", "S-2"], "never a silent skip"
    missing, bad = events
    assert missing["applied"] is False and missing["error"] == "no story.patch"
    assert missing["role"] == "developer[S-1]"
    assert missing["patch"] == _story_patch(ledger, "S-1")
    assert bad["applied"] is False and "does not apply" in bad["error"]
    assert "files" not in bad
    assert d.landed == [], "neither reaches a later session's origin"
    assert (tree / "README.md").read_text(encoding="utf-8") == "hello\n", "the tree is untouched"
    assert _git(tree, "status", "--porcelain").strip() == ""
    # The record survives as JSON on the trace, so the FLOW reads it from disk.
    lines = (Path(ledger["run_dir"]) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in lines if json.loads(line).get("phase") == PHASE_LANDED) == 2


def test_the_preflight_is_never_landed(tmp_path: Path) -> None:
    d, ledger, _client = _with_origin(tmp_path, {"developer[test_preflight]": NEW_FILE_PATCH})
    tree = Path(ledger["workspace"])
    asyncio.run(d.preflight_agent().invoke_async("preflight"))
    agent_dir = next((Path(ledger["run_dir"]) / AGENTS_DIR).glob("preflight-*"))
    assert (agent_dir / STORY_PATCH).exists(), "the fake wrote one; the dispatcher ignored it"
    assert not (tree / "NEW.txt").exists()
    assert d.landed == [] and _landed_events(ledger) == []
    assert _git(tree, "status", "--porcelain").strip() == ""


# -- a members origin --------------------------------------------------------------------------------


def _estate(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Two bare mirrors (`alpha.git`, `beta.git`) with one commit each; `(bare, {repo: HEAD})`."""
    bare = tmp_path / "bare"
    bare.mkdir(parents=True)
    pins: dict[str, str] = {}
    for repo in ("alpha", "beta"):
        work = tmp_path / "origin" / repo
        work.mkdir(parents=True)
        _git(work, "init", "-q", "-b", "main")
        (work / "src").mkdir()
        (work / "src" / "a.py").write_text(f"print('{repo}')\n", encoding="utf-8")
        _git(work, "add", "-A")
        _git(work, "commit", "-q", "-m", "first")
        pins[repo] = _git(work, "rev-parse", "HEAD").strip()
        _git(tmp_path, "clone", "-q", "--bare", str(work), str(bare / f"{repo}.git"))
    return bare, pins


def _members_json(bare: Path, pins: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "repo": "alpha",
            "dest": "alpha",
            "source": str(bare / "alpha.git"),
            "pin": pins["alpha"],
            "eager": True,
        },
        {
            "repo": "beta",
            "dest": "scratch/beta",
            "source": str(bare / "beta.git"),
            "pin": pins["beta"],
            "eager": False,
        },
    ]


TWO_REPO_PATCH = (
    "diff --git a/alpha/src/a.py b/alpha/src/a.py\n"
    "--- a/alpha/src/a.py\n"
    "+++ b/alpha/src/a.py\n"
    "@@ -1 +1 @@\n"
    "-print('alpha')\n"
    "+print('alpha2')\n"
    "\n"
    "diff --git a/beta/new.txt b/beta/new.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/beta/new.txt\n"
    "@@ -0,0 +1,1 @@\n"
    "+hello\n"
)
UNKNOWN_REPO_PATCH = (
    "diff --git a/gamma/g.txt b/gamma/g.txt\n"
    "new file mode 100644\n"
    "--- /dev/null\n"
    "+++ b/gamma/g.txt\n"
    "@@ -0,0 +1,1 @@\n"
    "+gamma\n"
)


def test_land_under_members_splits_by_repo_and_records_repos(tmp_path: Path) -> None:
    """The ledger origin carries `members`; the child's payload carries them too; `land` splits
    the published patch by repository prefix, clones the peer the patch names and the root lacks,
    applies each section in its clone, records `efs/landed` with `repos` (per-repository results),
    `applied` = every section applied and `files` = the sum; a section for a repository no member
    names fails that landing, which never joins `landed`."""
    bare, pins = _estate(tmp_path / "estate")
    members = _members_json(bare, pins)
    client = PatchClient(
        lambda sid, payload: PatchSession(
            {
                "developer[S-1]": TWO_REPO_PATCH,
                "developer[S-2]": TWO_REPO_PATCH.replace(
                    "-print('alpha')", "-print('alpha2')"
                ).replace("+print('alpha2')", "+print('alpha3')")
                + UNKNOWN_REPO_PATCH,
                "developer[S-3]": "",
            }.get(payload["label"])
        )
    )
    d, ledger = _dispatcher(tmp_path, client)
    origin = {
        "source": str(bare / "alpha.git"),
        "pin": pins["alpha"],
        "patches": [],
        "members": members,
    }
    ledger[LEDGER_ORIGIN_KEY] = dict(origin)
    # The orchestrator's root: the start clone at `<root>/alpha`, `scratch/` empty.
    root = Path(ledger["workspace"])
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "clone", "-q", str(bare / "alpha.git"), "alpha")
    (root / "scratch").mkdir()

    asyncio.run(d.build_child("S-1").invoke_async("build S-1"))
    first = _payload_of(client, "developer[S-1]")
    assert first["origin"]["members"] == members, "the payload's origin carries the members"
    assert first["origin"]["patches"] == []
    s1_patch = _story_patch(ledger, "S-1")
    assert d.landed == [s1_patch]
    assert (root / "alpha" / "src" / "a.py").read_text(encoding="utf-8") == "print('alpha2')\n"
    assert (root / "scratch" / "beta" / "new.txt").read_text(encoding="utf-8") == "hello\n"
    assert (root / "scratch" / "beta" / ".git").exists(), "the peer was cloned from its mirror"
    (event,) = _landed_events(ledger)
    assert event["role"] == "developer[S-1]" and event["story"] == "S-1"
    assert event["patch"] == s1_patch
    assert event["applied"] is True and event["files"] == 2
    assert "error" not in event
    assert event["repos"] == [
        {"repo": "alpha", "applied": True, "files": 1, "error": "", "cloned": False},
        {"repo": "beta", "applied": True, "files": 1, "error": "", "cloned": True},
    ]
    # The second child: alpha applies, beta's new file already exists byte-equal (skipped),
    # gamma has no member.
    asyncio.run(d.build_child("S-2").invoke_async("build S-2"))
    second = _payload_of(client, "developer[S-2]")
    assert second["origin"]["patches"] == [s1_patch]
    assert second["origin"]["members"] == members
    bad = _landed_events(ledger)[1]
    assert bad["applied"] is False
    assert [r["repo"] for r in bad["repos"]] == ["alpha", "beta", "gamma"]
    by_repo = {r["repo"]: r for r in bad["repos"]}
    assert by_repo["alpha"]["applied"] is True
    assert by_repo["beta"]["applied"] is True and by_repo["beta"]["skipped_identical"] == [
        "new.txt"
    ]
    assert bad["skipped_identical"] == ["beta/new.txt"]
    assert by_repo["gamma"] == {
        "repo": "gamma",
        "applied": False,
        "files": 0,
        "error": "no member gamma",
        "cloned": False,
    }
    assert bad["files"] == 1, "the sum over the applied sections"
    assert "gamma" in bad["error"] and "beta" not in bad["error"]
    assert d.landed == [s1_patch, _story_patch(ledger, "S-2")], "one section applied: it lands"
    # An empty patch stays a success that changes nothing.
    asyncio.run(d.build_child("S-3").invoke_async("build S-3"))
    empty = _landed_events(ledger)[2]
    assert empty["applied"] is True and empty["files"] == 0 and "repos" not in empty
    assert d.landed == [s1_patch, _story_patch(ledger, "S-2")]
    assert ledger[LEDGER_ORIGIN_KEY] == origin, "the ledger's origin is never mutated"
