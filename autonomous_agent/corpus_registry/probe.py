"""Reaching the repositories of a registration: reachability with the machine's own git
credentials, the fetch of every repository at its pin into the corpus cache, and the toolchain of
each from its pinned tree.

The cache layout is the benchmark package's own (`<corpus_dir>/<derived name>/<repo>/` detached at
the pin, `pins.json` written last), restated here because the product never imports it, so a
registered corpus is present at its first launch.
Git is never allowed to prompt, and its output is reported as one line without any `user:secret@`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent import project_config
from autonomous_agent.corpus_registry.registry import built_in_names, dir_name, without_userinfo

PINS_FILENAME = "pins.json"
CORPUS_CACHE_ENV = "AA_CORPUS_CACHE"
CORPUS_DIR_ENV = "LOREKEEPER_CORPUS_DIR"
REACH_TIMEOUT_S = 60.0
FETCH_TIMEOUT_S = 900.0
#: The first depth of a branch fetch when the server refuses a commit id; doubled until the pin is
#: on the fetched history or the history is complete.
FALLBACK_DEPTH = 50
PROGRESS_EVERY = 10


class GitFailure(RuntimeError):
    """A git step failed; the message is its last line, without a credential."""


def corpus_dir(env: Mapping[str, str] | None = None) -> Path:
    """The corpus cache: `AA_CORPUS_CACHE`, `LOREKEEPER_CORPUS_DIR`, else `[harness] corpus_dir` of
    the project file under the operator's overlay, in the backend's scope."""
    environ = os.environ if env is None else env
    chosen = environ.get(CORPUS_CACHE_ENV) or environ.get(CORPUS_DIR_ENV)
    if not chosen:
        backend = environ.get("AA_AGENT_BACKEND")
        scope = (
            project_config.environment_for(backend) if backend in ("docker", "agentcore") else None
        )
        document = project_config.resolve(project_config.merged(env), scope)
        chosen = str(project_config.lookup(document, "harness.corpus_dir"))
    return Path(chosen).expanduser()


def corpus_root(name: str, env: Mapping[str, str] | None = None) -> Path:
    return corpus_dir(env) / dir_name(name)


#: The directories the harness derives beside a corpus's clones: `<derived name><suffix>`.
DERIVED_SUFFIXES: tuple[str, ...] = ("-abx-multirepo", "-multirepo", "-work")


def corpus_directories(name: str) -> tuple[str, ...]:
    """The directory names a corpus owns under the corpus cache: its clones, then its layouts."""
    base = dir_name(name)
    return (base, *(base + suffix for suffix in DERIVED_SUFFIXES))


def remove_corpus_directories(
    cache: Path, name: str, *, others: Sequence[str] = ()
) -> tuple[list[Path], list[Path]]:
    """Remove the directories of the registered corpus `name` under `cache`: `(removed, left)`.

    A link is unlinked, never followed. A directory is removed only when it is a direct child of
    `cache` after resolution. A directory that belongs to a built-in corpus, or to one of the
    registered corpora `others`, is left even when its name is also a derived name of `name`."""
    removed: list[Path] = []
    left: list[Path] = []
    if name in built_in_names():
        return removed, left
    protected = {
        owned
        for other in (*built_in_names(), *others)
        if other != name
        for owned in corpus_directories(other)
    }
    try:
        home = cache.resolve()
    except OSError:
        return removed, left
    for directory in corpus_directories(name):
        path = cache / directory
        if path.is_symlink():
            path.unlink()
            removed.append(path)
            continue
        if not path.exists():
            continue
        if directory in protected or not path.is_dir() or path.resolve().parent != home:
            left.append(path)
            continue
        shutil.rmtree(path)
        removed.append(path)
    return removed, left


def git_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment git runs in: the process's own (so the machine's credential helper and ssh
    agent work) with every prompt switched off."""
    out = dict(os.environ if env is None else env)
    out["GIT_TERMINAL_PROMPT"] = "0"
    out["GIT_ASKPASS"] = "true"
    out["SSH_ASKPASS"] = "true"
    out["GCM_INTERACTIVE"] = "never"
    out["GIT_SSH_COMMAND"] = out.get("GIT_SSH_COMMAND") or "ssh -o BatchMode=yes"
    if "BatchMode" not in out["GIT_SSH_COMMAND"]:
        out["GIT_SSH_COMMAND"] += " -o BatchMode=yes"
    return out


def last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return without_userinfo(lines[-1])[:300] if lines else "no output from git"


def _git(*args: str, cwd: Path | None = None, timeout_s: float = FETCH_TIMEOUT_S) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env=git_environment(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise GitFailure(f"no answer within {int(timeout_s)} s") from None
    except OSError as error:
        raise GitFailure(f"git could not run: {error.strerror or error}") from None
    if proc.returncode != 0:
        raise GitFailure(last_line(proc.stderr or proc.stdout))
    return proc.stdout


def reachable(url: str, *, timeout_s: float = REACH_TIMEOUT_S) -> str | None:
    """`None` when `git ls-remote` reaches `url`, else git's last line (no credential)."""
    try:
        _git("ls-remote", "--exit-code", url, "HEAD", timeout_s=timeout_s)
    except GitFailure as failure:
        return str(failure)
    return None


def at_pin(clone: Path, sha: str) -> bool:
    if not (clone / ".git").exists():
        return False
    try:
        return _git("rev-parse", "HEAD", cwd=clone, timeout_s=60).strip() == sha
    except GitFailure:
        return False


def _has_commit(clone: Path, sha: str) -> bool:
    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=clone, timeout_s=60)
    except GitFailure:
        return False
    return True


def _is_shallow(clone: Path) -> bool:
    try:
        return (
            _git("rev-parse", "--is-shallow-repository", cwd=clone, timeout_s=60).strip() == "true"
        )
    except GitFailure:
        return False


def fetch_at_pin(clone: Path, url: str, branch: str, sha: str) -> bool:
    """Leave `clone` detached at `sha`: the commit id first (`fetch --depth 1 origin <sha>`), and
    when the server refuses a commit id, `branch` deepened until the pin is on the fetched history.
    Returns whether the branch fallback was needed; `GitFailure` otherwise."""
    if not (clone / ".git").exists():
        clone.mkdir(parents=True, exist_ok=True)
        _git("init", "-q", str(clone))
        _git("remote", "add", "origin", url, cwd=clone)
    else:
        _git("remote", "set-url", "origin", url, cwd=clone)
    fallback = False
    try:
        _git("fetch", "-q", "--depth", "1", "origin", sha, cwd=clone)
        target = "FETCH_HEAD"
    except GitFailure as by_id:
        if not branch:
            raise
        fallback = True
        depth = FALLBACK_DEPTH
        while True:
            try:
                _git("fetch", "-q", "--depth", str(depth), "origin", branch, cwd=clone)
            except GitFailure as by_branch:
                raise GitFailure(f"{by_branch} (by commit id: {by_id})") from None
            if _has_commit(clone, sha):
                break
            if not _is_shallow(clone):
                raise GitFailure(
                    f"the pin {sha[:12]} is not on the history of branch {branch} "
                    f"(by commit id: {by_id})"
                ) from None
            depth *= 2
        target = sha
    _git("checkout", "-q", "--detach", target, cwd=clone)
    head = _git("rev-parse", "HEAD", cwd=clone).strip()
    if head != sha:
        raise GitFailure(f"HEAD is {head[:12]} after the checkout, not the pin {sha[:12]}")
    return fallback


def detect_toolchain(tree: Path) -> str:
    """`maven` for a root `pom.xml` (also beside a `package.json`), `node` for a root
    `package.json`, else `none`."""
    if (tree / "pom.xml").is_file():
        return "maven"
    if (tree / "package.json").is_file():
        return "node"
    return "none"


def write_pins(root: Path, members: Sequence[Mapping[str, Any]]) -> Path:
    """`root/pins.json`: `{name: sha}` sorted, two-space indent, one trailing newline."""
    pins = {str(row["name"]): str(row["pinned_sha"]) for row in members}
    path = root / PINS_FILENAME
    path.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


@dataclass
class FetchResult:
    root: Path
    toolchains: dict[str, str] = field(default_factory=dict)
    #: `(repository, git's last line)` for each repository that could not be left at its pin.
    failures: list[tuple[str, str]] = field(default_factory=list)
    fetched: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0


def fetch_members(
    name: str,
    members: Sequence[Mapping[str, Any]],
    env: Mapping[str, str] | None = None,
    *,
    mono: bool = False,
    progress: Any = None,
) -> FetchResult:
    """Every repository of the corpus `name` detached at its pin under the corpus cache, and its
    toolchain. `pins.json` is removed first and written last, only when every repository is at its
    pin. `mono`: the one repository is the corpus directory itself (the layout a mono corpus is
    read in) and no pins record is written."""
    started = time.monotonic()
    stream = sys.stderr if progress is None else progress
    root = corpus_root(name, env)
    root.mkdir(parents=True, exist_ok=True)
    result = FetchResult(root=root)
    record = root / PINS_FILENAME
    if record.exists():
        record.unlink()
    total = len(members)
    for done, row in enumerate(members, start=1):
        repo = str(row["name"])
        clone = root if mono else root / repo
        try:
            if not at_pin(clone, str(row["pinned_sha"])):
                fallback = fetch_at_pin(
                    clone,
                    str(row["clone_url"]),
                    str(row.get("branch") or ""),
                    str(row["pinned_sha"]),
                )
                result.fetched.append(repo)
                if fallback:
                    result.fallbacks.append(repo)
            result.toolchains[repo] = detect_toolchain(clone)
        except GitFailure as failure:
            result.failures.append((repo, str(failure)))
        if done % PROGRESS_EVERY == 0 and done < total:
            print(f"fetch: {done}/{total} repositories…", file=stream)
    if not result.failures and not mono:
        write_pins(root, members)
    result.elapsed_s = time.monotonic() - started
    return result
