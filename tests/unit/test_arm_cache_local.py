"""Arm caches off EFS - the launch file and the arm server: arm caches are chained, not copied.

`ArmLauncher.launch(..., cache=)` writes `cache` (`{placeholder, snapshot}`) into `arm-launch.json`
only when an origin is given. `arm_server`: after the tree is materialised, `<work root>/<launch id>/
cache/{m2,npm,go}` is made, `cache.placeholder` → the local cache path in every argv element and env
value (as `tree_placeholder`), and when the snapshot holds `m2/repository`, `MAVEN_ARGS` gains
`-Dmaven.repo.local.tail=<snapshot>/m2/repository` and the snapshot's `settings.xml` is copied into
the local `m2/`; `arm-exit.json` carries `cache` (`path`, `how: chained|empty`) and `cache_seeded_s`.
Without `cache` in the document none of this happens.

Hermetic: a fixture repository under `tmp_path` as the corpus mirror, `tmp_path` as the EFS root,
`sh -c` as the CLI, an injected work-root chooser.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from extensions.agentcore import arm_server, local_tree
from extensions.agentcore.arm_launch import ArmLauncher
from extensions.agentcore.constants import ARM_EXIT_FILE, ARM_LAUNCH_FILE

INVOCATION_ID = "aa-05112026T1843-0123456789abcdef0123456789abcdef"
RUN_ID = "benchmark-train-ticket-2-card-shortfall-05112026T1843"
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
    source = tmp_path / "corpora" / "train-ticket"
    (source / "ts-alpha").mkdir(parents=True)
    (source / "ts-alpha" / "A.java").write_text("class A {}\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=source)
    _git("add", "-A", ".", cwd=source)
    _git("commit", "-q", "-m", "pin", cwd=source)
    return source, _git("rev-parse", "HEAD", cwd=source).strip()


def _snapshot(tmp_path: Path, *, settings: bool = True) -> Path:
    """A Maven snapshot in `efs.current_snapshot`'s shape: `m2/repository` and, when asked, the
    offline `m2/settings.xml`."""
    snapshot = tmp_path / "aa" / "m2" / "snapshot-deadbeef"
    (snapshot / "m2" / "repository").mkdir(parents=True)
    if settings:
        (snapshot / "m2" / "settings.xml").write_text("<settings/>\n", encoding="utf-8")
    return snapshot


class _FakeSessionClient:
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


def test_launch_document_carries_cache_only_with_an_origin(tmp_path: Path) -> None:
    """`cache={placeholder, snapshot}` is written only when an origin is given; a local-first
    launch without `cache` writes no key; no origin → no key whatever `cache` says."""
    run_dir = tmp_path / RUN_ID
    placeholder = run_dir / "wt-a-1"
    cache_placeholder = run_dir / "cache-a-1"
    common: dict[str, Any] = {
        "run_dir": run_dir,
        "arm": "a",
        "trial": 1,
        "argv": ["claude", "-p", "do", "--add-dir", str(placeholder)],
        "cwd": placeholder,
        "env": {"MAVEN_ARGS": f"-Dmaven.repo.local={cache_placeholder}/m2/repository"},
        "stream_path": run_dir / "stream-a-1.jsonl",
        "timeout_s": 30,
        "invocation_id": INVOCATION_ID,
    }
    cache = {"placeholder": str(cache_placeholder), "snapshot": "/mnt/aa/m2/snapshot-deadbeef"}

    plain = _FakeSessionClient()
    ArmLauncher(plain, ARN, poll_s=0.01, status_probe_s=0.02).launch(**common, cache=cache)
    assert plain.launched is not None and "cache" not in plain.launched

    origin = {"source": str(tmp_path / "corpora"), "pin": "a" * 40, "patches": []}
    local_first: dict[str, Any] = {
        "origin": origin,
        "tree_placeholder": str(placeholder),
        "diff_path": run_dir / "diff-a-1.patch",
    }
    without = _FakeSessionClient()
    ArmLauncher(without, ARN, poll_s=0.01, status_probe_s=0.02).launch(**common, **local_first)
    assert without.launched is not None and "cache" not in without.launched

    with_cache = _FakeSessionClient()
    ArmLauncher(with_cache, ARN, poll_s=0.01, status_probe_s=0.02).launch(
        **common, **local_first, cache=cache
    )
    assert with_cache.launched is not None
    assert with_cache.launched["cache"] == {
        "placeholder": str(cache_placeholder),
        "snapshot": "/mnt/aa/m2/snapshot-deadbeef",
    }

    no_snapshot = _FakeSessionClient()
    ArmLauncher(no_snapshot, ARN, poll_s=0.01, status_probe_s=0.02).launch(
        **common, **local_first, cache={"placeholder": str(cache_placeholder), "snapshot": None}
    )
    assert no_snapshot.launched is not None
    assert no_snapshot.launched["cache"] == {
        "placeholder": str(cache_placeholder),
        "snapshot": None,
    }


# --- the arm server --------------------------------------------------------------------------------


def _launch_file(
    tmp_path: Path, argv: list[str], *, env: dict[str, str] | None = None, **extra: Any
) -> tuple[Path, Path, Path]:
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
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


def _probe_argv(run_dir: Path, cache_placeholder: str) -> list[str]:
    """A CLI that records its `MAVEN_ARGS`, `NPM_CONFIG_CACHE`, `GOMODCACHE` and one argv element."""
    return [
        "sh",
        "-c",
        (
            f'printf %s "$MAVEN_ARGS" > {run_dir}/maven.txt && '
            f'printf %s "$NPM_CONFIG_CACHE" > {run_dir}/npm.txt && '
            f'printf %s "$GOMODCACHE" > {run_dir}/go.txt && '
            f'printf %s "$0" > {run_dir}/arg.txt'
        ),
        f"{cache_placeholder}/go",
    ]


def test_server_substitutes_cache_placeholder_and_chains_the_snapshot(tmp_path: Path) -> None:
    """`<work root>/<launch id>/cache/{m2,npm,go}` is made; the placeholder in argv and env is
    the local cache path; `MAVEN_ARGS` keeps the harness's shape against the local head, gains the
    snapshot's tail, and `-s` points at the copied `settings.xml`; the record says `chained`."""
    source, pin = _mirror(tmp_path)
    snapshot = _snapshot(tmp_path)
    work = tmp_path / "work"
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    placeholder = str(run_dir / "wt-a-1")
    cache_placeholder = str(run_dir / "cache-a-1")
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        _probe_argv(run_dir, cache_placeholder),
        env={
            "MAVEN_ARGS": (
                f"-Dmaven.repo.local={cache_placeholder}/m2/repository "
                f"-s {cache_placeholder}/m2/settings.xml"
            ),
            "NPM_CONFIG_CACHE": f"{cache_placeholder}/npm",
            "GOMODCACHE": f"{cache_placeholder}/go",
        },
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=placeholder,
        diff_path=str(run_dir / "diff-a-1.patch"),
        cache={"placeholder": cache_placeholder, "snapshot": str(snapshot)},
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.cache == {"placeholder": cache_placeholder, "snapshot": str(snapshot)}

    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["status"] == "exited" and record["returncode"] == 0, record["stderr_tail"]
    local_cache = work / launch.launch_id / "cache"
    assert record["cache"]["how"] == "chained"
    assert Path(record["cache"]["path"]) == local_cache
    assert isinstance(record["cache_seeded_s"], float) and record["cache_seeded_s"] >= 0.0
    maven = shlex.split((run_dir / "maven.txt").read_text(encoding="utf-8"))
    assert maven == [
        f"-Dmaven.repo.local={local_cache}/m2/repository",
        "-s",
        f"{local_cache}/m2/settings.xml",
        f"-Dmaven.repo.local.tail={snapshot}/m2/repository",
    ]
    assert (run_dir / "npm.txt").read_text(encoding="utf-8") == f"{local_cache}/npm"
    assert (run_dir / "go.txt").read_text(encoding="utf-8") == f"{local_cache}/go"
    assert (run_dir / "arg.txt").read_text(encoding="utf-8") == f"{local_cache}/go"
    assert not Path(cache_placeholder).exists(), "nothing was created on EFS at the placeholder"
    exit_record = json.loads(launch.exit_file.read_text(encoding="utf-8"))
    assert exit_record["cache"] == record["cache"]
    assert exit_record["cache_seeded_s"] == record["cache_seeded_s"]


def test_server_copies_settings_and_leaves_the_snapshot_in_place(tmp_path: Path) -> None:
    """The one file copied is `settings.xml`, into the local `m2/`; `m2/repository` is created
    empty under the local head and the snapshot's repository is not copied."""
    source, pin = _mirror(tmp_path)
    snapshot = _snapshot(tmp_path)
    (snapshot / "m2" / "repository" / "org").mkdir()
    (snapshot / "m2" / "repository" / "org" / "x.jar").write_bytes(b"jar")
    work = tmp_path / "work"
    run_dir = tmp_path / "aa" / "runs" / RUN_ID
    cache_placeholder = str(run_dir / "cache-a-1")
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        [
            "sh",
            "-c",
            f"cp -r {cache_placeholder}/m2 {run_dir}/seen-m2 && ls {cache_placeholder} > {run_dir}/ls.txt",
        ],
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(run_dir / "wt-a-1"),
        diff_path=str(run_dir / "diff-a-1.patch"),
        cache={"placeholder": cache_placeholder, "snapshot": str(snapshot)},
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["returncode"] == 0, record["stderr_tail"]
    assert (run_dir / "seen-m2" / "settings.xml").read_text(encoding="utf-8") == "<settings/>\n"
    assert not (run_dir / "seen-m2" / "repository" / "org").exists(), "the snapshot is not copied"
    assert sorted((run_dir / "ls.txt").read_text(encoding="utf-8").split()) == ["go", "m2", "npm"]


def test_server_without_snapshot_records_empty_cache(tmp_path: Path) -> None:
    """`snapshot: null` (or a directory without `m2/repository`) → the three directories, the
    substitution, no tail added, no `settings.xml`, and `how: empty`."""
    source, pin = _mirror(tmp_path)
    work = tmp_path / "work"
    run_dir = tmp_path / "aa" / "runs" / RUN_ID
    cache_placeholder = str(run_dir / "cache-a-1")
    bare = tmp_path / "aa" / "m2" / "snapshot-bare"
    bare.mkdir(parents=True)  # a directory, but no m2/repository
    for snapshot in (None, str(bare)):
        for leftover in ("maven.txt", "npm.txt", "go.txt", "arg.txt", "stream-a-1.jsonl"):
            (run_dir / leftover).unlink(missing_ok=True)
        local_tree.remove_tree(work)
        root, launch_file, run_dir = _launch_file(
            tmp_path,
            _probe_argv(run_dir, cache_placeholder),
            env={
                "MAVEN_ARGS": f"-Dmaven.repo.local={cache_placeholder}/m2/repository",
                "NPM_CONFIG_CACHE": f"{cache_placeholder}/npm",
            },
            origin={"source": str(source), "pin": pin, "patches": []},
            tree="wt-a-1",
            tree_placeholder=str(run_dir / "wt-a-1"),
            diff_path=str(run_dir / "diff-a-1.patch"),
            cache={"placeholder": cache_placeholder, "snapshot": snapshot},
        )
        launch = arm_server.read_launch_file(launch_file, root=root)
        assert launch.cache == {"placeholder": cache_placeholder, "snapshot": snapshot}
        record = arm_server.run_arm_launch(
            launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
        )
        assert record["returncode"] == 0, record["stderr_tail"]
        local_cache = work / launch.launch_id / "cache"
        assert record["cache"] == {
            "path": str(local_cache),
            "how": "empty",
            "snapshot": None,
        }, "the record names the chained snapshot, none here"
        assert record["cache_seeded_s"] >= 0.0
        assert (run_dir / "maven.txt").read_text(encoding="utf-8") == (
            f"-Dmaven.repo.local={local_cache}/m2/repository"
        ), "no tail without a snapshot repository"
        assert (run_dir / "npm.txt").read_text(encoding="utf-8") == f"{local_cache}/npm"
        assert (run_dir / "go.txt").read_text(encoding="utf-8") == "", "GOMODCACHE not invented"
        assert (run_dir / "arg.txt").read_text(encoding="utf-8") == f"{local_cache}/go"


def test_exit_record_carries_cache_seeded_s(tmp_path: Path) -> None:
    """`cache_seeded_s` is on the record and in `arm-exit.json`; `MAVEN_ARGS` is created when
    the document's env lacks it and a snapshot is chained; and a local-first launch **without**
    `cache` writes neither key."""
    source, pin = _mirror(tmp_path)
    snapshot = _snapshot(tmp_path, settings=False)
    work = tmp_path / "work"
    run_dir = tmp_path / "aa" / "runs" / RUN_ID
    cache_placeholder = str(run_dir / "cache-a-1")
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        ["sh", "-c", f'printf %s "$MAVEN_ARGS" > {run_dir}/maven.txt'],
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(run_dir / "wt-a-1"),
        diff_path=str(run_dir / "diff-a-1.patch"),
        cache={"placeholder": cache_placeholder, "snapshot": str(snapshot)},
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["returncode"] == 0, record["stderr_tail"]
    assert record["cache"]["how"] == "chained"
    assert isinstance(record["cache_seeded_s"], float)
    exit_record = json.loads(launch.exit_file.read_text(encoding="utf-8"))
    assert exit_record["cache_seeded_s"] == record["cache_seeded_s"]
    assert exit_record["cache"] == record["cache"]
    assert (run_dir / "maven.txt").read_text(encoding="utf-8") == (
        f"-Dmaven.repo.local.tail={snapshot}/m2/repository"
    ), "the key is created when absent"
    local_cache = work / launch.launch_id / "cache"
    assert not (local_cache / "m2" / "settings.xml").exists(), "no settings.xml to copy"

    # Without `cache`: the plain local-first record, key for key.
    local_tree.remove_tree(work)
    root, launch_file, run_dir = _launch_file(
        tmp_path,
        ["sh", "-c", "true"],
        origin={"source": str(source), "pin": pin, "patches": []},
        tree="wt-a-1",
        tree_placeholder=str(run_dir / "wt-a-1"),
        diff_path=str(run_dir / "diff-a-1.patch"),
    )
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert launch.cache is None
    record = arm_server.run_arm_launch(
        launch, environ={local_tree.WORK_ROOT_ENV: str(work)}, clock=lambda: 1.0
    )
    assert record["returncode"] == 0
    assert "cache" not in record and "cache_seeded_s" not in record
    assert not (work / launch.launch_id / "cache").exists()
