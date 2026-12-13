"""Arms A and B local-first on the mono layout - the launch file and the arm server.

`ArmLauncher.launch(..., origin=, tree_placeholder=, diff_path=)` writes `origin`, `tree`,
`tree_placeholder` and `diff_path` into `arm-launch.json` only when an origin is given (`cwd` is
written too, for a server that reads only it). `arm_server`: with `origin` it chooses a work root (none → an exit record
`exited` / `RETURNCODE_NOT_STARTED` naming the disk, nothing run), materialises the tree under
`<work root>/<launch id>/<tree>`, substitutes `tree_placeholder` → the local path in every argv
element and env value, runs the CLI with the local tree as cwd, publishes `tree_patch(tree, base)` to
`diff_path` and removes the tree; `arm-exit.json` carries `materialised` and `published`. Without
`origin` the server runs the CLI in `cwd` and does none of this.

Hermetic: a fixture repository under `tmp_path` as the corpus mirror, `tmp_path` as the EFS root,
`sh -c` as the CLI, an injected work-root chooser.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore import arm_server, local_tree
from extensions.agentcore.arm_launch import ArmLauncher, ArmResult
from extensions.agentcore.constants import (
    ARM_EXIT_FILE,
    ARM_LAUNCH_FILE,
    PUBLISH_DISCARDED,
    PUBLISH_PATCH,
)

INVOCATION_ID = "aa-05112026T1500-0123456789abcdef0123456789abcdef"
RUN_ID = "benchmark-train-ticket-2-card-shortfall-05112026T1500"
ARN = "arn:aws:bedrock-agentcore:eu-west-1:141145164275:runtime/aa_arm"

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _mirror(tmp_path: Path) -> tuple[Path, str]:
    """The corpus mirror a session materialises from: one commit with a service directory."""
    source = tmp_path / "corpora" / "train-ticket"
    (source / "ts-alpha").mkdir(parents=True)
    (source / "ts-alpha" / "A.java").write_text("class A {}\n", encoding="utf-8")
    (source / "pom.xml").write_text("<project></project>\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=source)
    _git("add", "-A", ".", cwd=source)
    _git("commit", "-q", "-m", "pin", cwd=source)
    return source, _git("rev-parse", "HEAD", cwd=source).strip()


class _FakeSessionClient:
    """Plays the arm runtime for the launcher: records the launch document, writes the stream and
    the exit file at once."""

    def __init__(self) -> None:
        self.launched: dict[str, Any] | None = None

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        if payload.get("action") == "status":
            return {"state": "running"}
        launch_file = Path(payload["launch_file"])
        self.launched = json.loads(launch_file.read_text(encoding="utf-8"))
        Path(self.launched["stream_path"]).write_text("", encoding="utf-8")

        def finish() -> None:
            launch_file.with_name(ARM_EXIT_FILE).write_text(
                json.dumps({"returncode": 0, "status": "exited", "stderr_tail": ""}),
                encoding="utf-8",
            )

        threading.Thread(target=finish, daemon=True).start()
        return {"accepted": True, "launch": payload.get("launch_id")}

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        return None


# --- the launch file -------------------------------------------------------------------------------


def test_the_launch_file_carries_the_origin_fields_only_when_given(tmp_path: Path) -> None:
    """With `origin` the document carries `origin`, `tree` (`wt-<arm>-<trial>`), `tree_placeholder`
    and `diff_path`, and keeps `cwd` (the placeholder) for a server that reads only it; without it the
    document carries none of the four keys."""
    run_dir = tmp_path / RUN_ID
    placeholder = run_dir / "wt-a-1"
    common: dict[str, Any] = {
        "run_dir": run_dir,
        "arm": "a",
        "trial": 1,
        "argv": ["claude", "-p", "do", "--add-dir", str(placeholder)],
        "cwd": placeholder,
        "env": {"HOME": "/home/agent", "CLAUDE_CONFIG_DIR": str(run_dir / "claude-config-a-1")},
        "stream_path": run_dir / "stream-a-1.jsonl",
        "timeout_s": 30,
        "invocation_id": INVOCATION_ID,
    }
    plain = _FakeSessionClient()
    result = ArmLauncher(plain, ARN, poll_s=0.01, status_probe_s=0.02).launch(**common)
    assert isinstance(result, ArmResult) and result.status == "exited"
    assert plain.launched is not None
    for key in ("origin", "tree", "tree_placeholder", "diff_path"):
        assert key not in plain.launched, f"{key} written without an origin"
    assert plain.launched["cwd"] == str(placeholder)

    origin = {"source": str(tmp_path / "corpora"), "pin": "a" * 40, "patches": []}
    with_origin = _FakeSessionClient()
    ArmLauncher(with_origin, ARN, poll_s=0.01, status_probe_s=0.02).launch(
        **common,
        origin=origin,
        tree_placeholder=str(placeholder),
        diff_path=run_dir / "diff-a-1.patch",
    )
    launched = with_origin.launched
    assert launched is not None
    assert launched["origin"] == origin
    assert launched["tree"] == "wt-a-1"
    assert launched["tree_placeholder"] == str(placeholder)
    assert launched["diff_path"] == str(run_dir / "diff-a-1.patch")
    assert launched["cwd"] == str(placeholder), "cwd still written - an older server reads it"


# --- the arm server --------------------------------------------------------------------------------


def _launch_file(
    tmp_path: Path, argv: list[str], *, env: dict[str, str] | None = None, **extra: Any
) -> tuple[Path, Path, Path]:
    """`(root, launch_file, run_dir)`: the EFS root, the launch document under `<root>/runs/<run>/`.
    The placeholder `wt-a-1` is **not** made unless the test makes it."""
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    run_dir.mkdir(parents=True)
    launch_file = run_dir / ARM_LAUNCH_FILE
    document: dict[str, Any] = {
        "argv": argv,
        "cwd": str(run_dir / "wt-a-1"),
        "env": {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(run_dir / "home"),
            **(env or {}),
        },
        "stream_path": str(run_dir / "stream-a-1.jsonl"),
        "timeout_s": 60,
        "invocation_id": INVOCATION_ID,
        "arm": "a",
        "trial": 1,
        **extra,
    }
    launch_file.write_text(json.dumps(document), encoding="utf-8")
    return root, launch_file, run_dir


def test_the_arm_server_materialises_substitutes_runs_publishes_and_removes(
    tmp_path: Path,
) -> None:
    """The tree is materialised under `<work root>/<launch id>/<tree>`, the placeholder in every
    argv element and env value becomes the local path, the child runs with the local tree as cwd,
    `diff_path` holds the child's new file, the exit record carries `materialised` and `published`,
    and the local tree is gone."""
    source, pin = _mirror(tmp_path)
    work = tmp_path / "work"
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    placeholder = str(run_dir / "wt-a-1")
    argv = [
        "sh",
        "-c",
        (
            f"echo x > {placeholder}/ts-alpha/new.txt && pwd > {run_dir}/cwd.txt && "
            f'printf %s "$AA_PROBE_DIR" > {run_dir}/env.txt'
        ),
    ]
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        argv,
        env={"AA_PROBE_DIR": f"{placeholder}/probe"},
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=placeholder,
        diff_path=str(run_dir / "diff-a-1.patch"),
    )
    assert not Path(placeholder).exists(), "the harness made no clone at the placeholder"
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.origin == {"source": str(source), "pin": pin, "patches": []}
    assert launch.tree == "wt-a-1" and launch.tree_placeholder == placeholder
    assert launch.diff_path == run_dir / "diff-a-1.patch"

    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["status"] == "exited" and record["returncode"] == 0, record["stderr_tail"]
    local = work / launch.launch_id / "wt-a-1"
    materialised = record["materialised"]
    assert Path(materialised["path"]) == local
    assert materialised["base"] == pin and materialised["files"] == 2
    assert materialised["patches"] == []
    published = record["published"]
    assert published["how"] == PUBLISH_PATCH
    assert Path(published["destination"]) == run_dir / "diff-a-1.patch"
    diff = (run_dir / "diff-a-1.patch").read_text(encoding="utf-8")
    assert "diff --git a/ts-alpha/new.txt b/ts-alpha/new.txt" in diff and "+x" in diff
    assert local_tree.touched_paths(diff) == ["ts-alpha/new.txt"]
    # The child saw the local tree, not the placeholder: as cwd and through the environment.
    seen_cwd = Path((run_dir / "cwd.txt").read_text(encoding="utf-8").strip())
    assert seen_cwd.resolve() == local.resolve()
    assert (run_dir / "env.txt").read_text(encoding="utf-8") == f"{local}/probe"
    assert not local.exists(), "the local tree is removed after the publish"
    assert record.get("removed") is True
    assert not Path(placeholder).exists(), "nothing was written at the placeholder"
    exit_record = json.loads(launch.exit_file.read_text(encoding="utf-8"))
    assert exit_record["published"] == published and exit_record["materialised"] == materialised


def test_without_an_origin_the_arm_server_is_unchanged(tmp_path: Path) -> None:
    """No `origin` → `read_launch_file` demands an existing `cwd`, the child runs there,
    and the exit record carries neither `materialised` nor `published`."""
    root, launch_file, run_dir = _launch_file(tmp_path, ["sh", "-c", f"pwd > {tmp_path}/cwd.txt"])
    with pytest.raises(ValueError, match="is not a directory"):
        arm_server.read_launch_file(launch_file, root=root)
    (run_dir / "wt-a-1").mkdir()
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.origin is None and launch.diff_path is None
    assert launch.tree == "wt-a-1" and launch.tree_placeholder == ""

    def never(env: Mapping[str, str]) -> local_tree.WorkRoot | None:
        raise AssertionError("no work root is chosen without an origin")

    record = arm_server.run_arm_launch(
        launch, environ={}, clock=lambda: 1.0, work_root_chooser=never
    )
    assert record["status"] == "exited" and record["returncode"] == 0
    assert "materialised" not in record and "published" not in record and "removed" not in record
    seen = Path((tmp_path / "cwd.txt").read_text(encoding="utf-8").strip())
    assert seen.resolve() == (run_dir / "wt-a-1").resolve()
    assert set(record) == {
        "launch_id",
        "invocation_id",
        "arm",
        "trial",
        "returncode",
        "status",
        "stderr_tail",
        "stream_path",
        "nofile",
        "started_at",
        "finished_at",
    }, "today's record, key for key"


def test_no_work_root_is_a_not_started_exit_record(tmp_path: Path) -> None:
    """No work root with room → `exited` with `RETURNCODE_NOT_STARTED`, a `stderr_tail` naming
    the disk, `published` discarded, and the argv never ran."""
    source, pin = _mirror(tmp_path)
    marker = tmp_path / "ran.txt"
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        ["sh", "-c", f"echo ran > {marker}"],
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(tmp_path / "aa" / "runs" / RUN_ID / "wt-a-1"),
        diff_path=str(tmp_path / "aa" / "runs" / RUN_ID / "diff-a-1.patch"),
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    record = arm_server.run_arm_launch(
        launch, environ={}, clock=lambda: 1.0, work_root_chooser=lambda env: None
    )
    assert record["status"] == "exited"
    assert record["returncode"] == arm_server.RETURNCODE_NOT_STARTED
    assert "disk" in record["stderr_tail"] and "work root" in record["stderr_tail"]
    assert not marker.exists(), "the argv must not run without a tree"
    assert record["materialised"] is None
    assert record["published"]["how"] == PUBLISH_DISCARDED
    assert "disk" in record["published"]["destination"]
    assert not (run_dir / "diff-a-1.patch").exists()
    assert json.loads(launch.exit_file.read_text(encoding="utf-8"))["returncode"] == (
        arm_server.RETURNCODE_NOT_STARTED
    )


def test_a_diff_path_outside_the_runs_directory_is_refused(tmp_path: Path) -> None:
    """`diff_path` must be `under` `<root>/runs/`, like the stream path."""
    source, pin = _mirror(tmp_path)
    root, launch_file, _ = _launch_file(
        tmp_path,
        ["true"],
        origin={"source": str(source), "pin": pin, "patches": []},
        tree_placeholder="/x",
        diff_path=str(tmp_path / "elsewhere.patch"),
    )
    with pytest.raises(ValueError):
        arm_server.read_launch_file(launch_file, root=root)


def test_the_arm_side_pin_admits_local_tree() -> None:
    """`arm_server` imports `local_tree`, so the arm-side module set names it."""
    from tests.unit.test_agentcore_agent_server import ARM_SIDE_IMPORTS, ARM_SIDE_MODULES

    assert "extensions/agentcore/local_tree.py" in ARM_SIDE_MODULES
    assert "extensions.agentcore.local_tree" in ARM_SIDE_IMPORTS


# --- a members origin ------------------------------------------------------------------------------


def _estate(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Two bare mirrors (`alpha.git`, `beta.git`) with one commit each; `(bare, {repo: HEAD})`."""
    bare = tmp_path / "bare"
    bare.mkdir(parents=True)
    pins: dict[str, str] = {}
    for repo in ("alpha", "beta"):
        work = tmp_path / "origin" / repo
        work.mkdir(parents=True)
        _git("init", "-q", "-b", "main", cwd=work)
        (work / "src").mkdir()
        (work / "src" / "a.py").write_text(f"print('{repo}')\n", encoding="utf-8")
        _git("add", "-A", cwd=work)
        _git("commit", "-q", "-m", "first", cwd=work)
        pins[repo] = _git("rev-parse", "HEAD", cwd=work).strip()
        _git("clone", "-q", "--bare", str(work), str(bare / f"{repo}.git"), cwd=tmp_path)
    return bare, pins


def test_members_launch_runs_cli_in_the_start_clone_and_publishes_the_collected_diff(
    tmp_path: Path,
) -> None:
    """A members origin materialises the root under `<work root>/<launch id>/<tree>` with the
    start clone at `<root>/alpha`; the launch's `cwd` (`<placeholder>/alpha`) is re-based onto the
    root and the CLI runs there; the placeholder substitution is unchanged; the published diff is
    `multi_patch` (the start clone's change and the peer the CLI cloned under `scratch/`); the exit
    record's `materialised` carries `members`, `bases` and `repos` (every repository under the root
    at publish time)."""
    bare, pins = _estate(tmp_path / "estate")
    members = [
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
    work = tmp_path / "work"
    root_dir = tmp_path / "aa"
    run_dir = root_dir / "runs" / RUN_ID
    placeholder = str(run_dir / "wt-x-1")
    argv = [
        "sh",
        "-c",
        (
            f"pwd > {run_dir}/cwd.txt && echo x > new.txt && "
            f"git clone -q {bare}/beta.git {placeholder}/scratch/beta && "
            f"echo y > {placeholder}/scratch/beta/b.txt && "
            f'printf %s "$AA_PROBE_DIR" > {run_dir}/env.txt'
        ),
    ]
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        argv,
        env={"AA_PROBE_DIR": f"{placeholder}/alpha/probe"},
        cwd=f"{placeholder}/alpha",
        origin={
            "source": str(bare / "alpha.git"),
            "pin": pins["alpha"],
            "patches": [],
            "members": members,
        },
        tree="wt-x-1",
        tree_placeholder=placeholder,
        diff_path=str(run_dir / "diff-x-1.patch"),
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.origin is not None and launch.origin["members"] == members
    assert launch.cwd == Path(placeholder) / "alpha"

    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["status"] == "exited" and record["returncode"] == 0, record["stderr_tail"]
    local = work / launch.launch_id / "wt-x-1"
    materialised = record["materialised"]
    assert Path(materialised["path"]) == local
    assert materialised["base"] == pins["alpha"]
    assert materialised["bases"] == {"alpha": pins["alpha"]}
    assert materialised["members"] == [
        {"repo": "alpha", "dest": "alpha", "cloned": True},
        {"repo": "beta", "dest": "scratch/beta", "cloned": False},
    ]
    assert materialised["repos"] == ["alpha", "beta"], "every repository under the root at publish"
    # The CLI ran in the start clone, re-based onto the local root.
    seen_cwd = Path((run_dir / "cwd.txt").read_text(encoding="utf-8").strip())
    assert seen_cwd.resolve() == (local / "alpha").resolve()
    assert (run_dir / "env.txt").read_text(encoding="utf-8") == f"{local}/alpha/probe"
    # The diff is repository-prefixed and covers both clones.
    published = record["published"]
    assert published["how"] == PUBLISH_PATCH
    assert Path(published["destination"]) == run_dir / "diff-x-1.patch"
    diff = (run_dir / "diff-x-1.patch").read_text(encoding="utf-8")
    assert local_tree.touched_paths(diff) == ["alpha/new.txt", "beta/b.txt"]
    assert "diff --git a/alpha/new.txt b/alpha/new.txt" in diff and "+x" in diff
    assert "diff --git a/beta/b.txt b/beta/b.txt" in diff and "+y" in diff
    assert not local.exists() and record.get("removed") is True
    assert not Path(placeholder).exists(), "nothing was written at the placeholder"
    exit_record = json.loads(launch.exit_file.read_text(encoding="utf-8"))
    assert exit_record["materialised"] == materialised and exit_record["published"] == published


# --- a placeholder cwd outside the runs root -------------------------------------------------------


def _multirepo_local_first_document(
    tmp_path: Path, *, with_origin: bool = True
) -> tuple[Path, Path, Path, str]:
    """`(root, launch_file, run_dir, placeholder)`: the document as the harness writes it for a
    multirepo arm under local-first — launch file, stream and diff under `<root>/runs/<run>/`, the
    placeholder (and so `cwd`, the cache placeholder) under a work root that is nowhere near it."""
    work = tmp_path / "work" / "aa-work" / INVOCATION_ID
    placeholder = str(work / "wt-a-1")
    extra: dict[str, Any] = {
        "cwd": f"{placeholder}/sdk-scheme-adapter",
        "tree": "wt-a-1",
        "tree_placeholder": placeholder,
        "cache": {"placeholder": str(work / "cache-a-1"), "snapshot": None},
    }
    if with_origin:
        extra["origin"] = {"source": str(tmp_path / "corpora"), "pin": "b" * 40, "patches": []}
        extra["diff_path"] = str(tmp_path / "aa" / "runs" / RUN_ID / "diff-a-1.patch")
    root, launch_file, run_dir = _launch_file(tmp_path, ["claude", "-p", "x"], **extra)
    return root, launch_file, run_dir, placeholder


def test_a_local_first_launch_accepts_a_cwd_outside_the_runs_root(tmp_path: Path) -> None:
    """With an origin the server takes `cwd` as the placeholder it is — verbatim, not resolved,
    not contained — and keeps `tree_placeholder` and the cache placeholder as written (a path such as
    `…/aa-work/<inv>/wt-a-1/sdk-scheme-adapter` is not under `/mnt/aa/runs`).
    """
    root, launch_file, run_dir, placeholder = _multirepo_local_first_document(tmp_path)
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.cwd == Path(f"{placeholder}/sdk-scheme-adapter")
    assert launch.tree_placeholder == placeholder and launch.tree == "wt-a-1"
    assert launch.cache == {
        "placeholder": str(Path(placeholder).parent / "cache-a-1"),
        "snapshot": None,
    }
    # The paths the server opens on EFS are the run directory's.
    assert launch.launch_file == launch_file.resolve()
    assert launch.stream_path == run_dir / "stream-a-1.jsonl"
    assert launch.diff_path == run_dir / "diff-a-1.patch"


def test_without_an_origin_a_cwd_outside_the_runs_root_is_still_refused(tmp_path: Path) -> None:
    """No origin → the containment check on `cwd` applies."""
    root, launch_file, _run_dir, _placeholder = _multirepo_local_first_document(
        tmp_path, with_origin=False
    )
    with pytest.raises(ValueError, match="is not under"):
        arm_server.read_launch_file(launch_file, root=root)


@pytest.mark.parametrize("cwd", ["wt-a-1/sdk-scheme-adapter", "/work/wt-a-1/../wt-b-1"])
def test_a_relative_or_dotdot_cwd_is_refused_even_with_an_origin(tmp_path: Path, cwd: str) -> None:
    """The two syntactic checks of `efs.under` apply — a relative or a `..` placeholder is refused."""
    root, launch_file, _run_dir, _placeholder = _multirepo_local_first_document(tmp_path)
    document = json.loads(launch_file.read_text(encoding="utf-8"))
    document["cwd"] = cwd
    launch_file.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="is not absolute|spells a '..' segment"):
        arm_server.read_launch_file(launch_file, root=root)


def test_the_launchers_multirepo_local_first_document_is_accepted_by_the_server(
    tmp_path: Path,
) -> None:
    """`ArmLauncher.launch` with the harness's multirepo local-first arguments (`run_dir` under
    the runs root; `cwd` and `tree_placeholder` under the work root; an origin)
    writes a document `read_launch_file(root=)` accepts — the launcher and the server agree."""
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    run_dir.mkdir(parents=True)
    work_root = tmp_path / "home" / ".cache" / "aa-work" / RUN_ID
    worktree = work_root / "wt-a-1"
    client = _FakeSessionClient()
    ArmLauncher(client, ARN, poll_s=0.01, status_probe_s=0.02).launch(
        run_dir=run_dir,
        arm="a",
        trial=1,
        argv=["claude", "-p", "x", "--add-dir", str(worktree / "scratch")],
        cwd=worktree / "sdk-scheme-adapter",
        env={"PATH": "/usr/bin:/bin", "HOME": str(worktree / "home")},
        stream_path=run_dir / "stream-a-1.jsonl",
        timeout_s=60,
        invocation_id=INVOCATION_ID,
        origin={"source": str(tmp_path / "corpora"), "pin": "c" * 40, "patches": []},
        tree_placeholder=str(worktree),
        diff_path=run_dir / "diff-a-1.patch",
        cache={"placeholder": str(work_root / "cache-a-1"), "snapshot": None},
    )
    assert client.launched is not None
    launch_file = run_dir / "launch-a-1" / ARM_LAUNCH_FILE
    assert launch_file.is_file(), "AA-493: the launch file is the run directory's"
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.cwd == worktree / "sdk-scheme-adapter"
    assert launch.tree_placeholder == str(worktree)
    assert launch.diff_path == run_dir / "diff-a-1.patch"
