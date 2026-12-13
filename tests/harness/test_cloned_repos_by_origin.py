"""``cloned_repos`` keys a clone on its origin URL when its directory is not a service name.

A clone of central-services-error-handling in ``scratch/cseh`` is counted in ``repos_cloned`` by
its origin, although its directory name is not the service's.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from autonomous_agent.harness.multirepo import cloned_repos

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}

SERVICES = ["central-ledger", "central-services-error-handling"]


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=_GIT_ENV)


def _repo(path: Path, origin: str | None = None) -> Path:
    path.mkdir(parents=True)
    _git("init", "-q", cwd=path)
    if origin is not None:
        _git("remote", "add", "origin", origin, cwd=path)
    return path


def _layout(tmp_path: Path) -> tuple[Path, Path]:
    cwd = _repo(tmp_path / "trial" / "central-ledger")
    scratch = tmp_path / "trial" / "scratch"
    scratch.mkdir()
    return cwd, scratch


def test_a_renamed_clone_is_counted_by_its_origin(tmp_path: Path) -> None:
    cwd, scratch = _layout(tmp_path)
    cseh = _repo(
        scratch / "cseh", "https://github.com/mojaloop/central-services-error-handling.git"
    )
    found = cloned_repos(cwd, scratch, SERVICES)
    assert found == {"central-ledger": cwd, "central-services-error-handling": cseh}


def test_a_directory_without_origin_is_skipped(tmp_path: Path) -> None:
    cwd, scratch = _layout(tmp_path)
    _repo(scratch / "cseh")  # no origin at all
    _repo(scratch / "other", "git://localhost/not-a-service.git")  # origin, but not the estate's
    assert cloned_repos(cwd, scratch, SERVICES) == {"central-ledger": cwd}


def test_exit_criteria_cloned_repos_by_origin(tmp_path: Path) -> None:
    """End to end: a by-name clone, a renamed clone with an scp-style origin and no ``.git`` suffix,
    and a renamed clone hidden under ``node_modules`` (pruned)."""
    cwd, scratch = _layout(tmp_path)
    ledger = _repo(scratch / "deeper" / "central-ledger")
    cseh = _repo(scratch / "cseh", "git@github.com:mojaloop/central-services-error-handling")
    _repo(
        scratch / "cseh" / "node_modules" / "x",
        "https://github.com/mojaloop/central-ledger.git",
    )
    _repo(
        scratch / "node_modules" / "dep",
        "https://github.com/mojaloop/central-ledger.git",
    )
    found = cloned_repos(tmp_path / "trial" / "not-a-repo", scratch, SERVICES)
    assert found == {"central-ledger": ledger, "central-services-error-handling": cseh}
    # The working repo keeps its own name, and the first find wins over a later one.
    assert cloned_repos(cwd, scratch, SERVICES)["central-ledger"] == cwd
