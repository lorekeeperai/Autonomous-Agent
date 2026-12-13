"""Stand-ins for launching a contained arm without a daemon: a recording process runner, a run
directory, and a repository daemon whose clones are made on the spot."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from autonomous_agent import processes

RUNTIME = "/usr/bin/docker"


IMAGE = "aa-arm:test"


CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
    "AWS_SECRET_ACCESS_KEY": "secret",
    "AWS_SESSION_TOKEN": "token",
}


class _Runner:
    """A `subprocess.run` stand-in: records every call, answers with what the test scripted."""

    def __init__(self, *outcomes: Any) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self._outcomes = list(outcomes)

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, dict(kwargs)))
        outcome = self._outcomes.pop(0) if self._outcomes else ""
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, tuple):
            # `(returncode, stdout)`: a container that exits non-zero with an empty stderr.
            returncode, stdout = outcome
            return processes.completed(list(argv), returncode, stdout=stdout, stderr="")
        return processes.completed(list(argv), 0, stdout=outcome, stderr="")


def _run(tmp_path: Path) -> Path:
    run_dir = tmp_path / "smoketest-t-25092026T1200"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class _Daemon:
    """`multirepo.RepoDaemon` as `run_multirepo_trial` uses it: a port, the bare dir, `clone`."""

    port = 9418

    def __init__(self, bare: Path) -> None:
        self.bare = bare

    def clone(self, name: str, dest: Path) -> Path:
        dest.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
        (dest / "package.json").write_text(json.dumps({"name": name}) + "\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(dest), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(dest),
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-q",
                "-m",
                "init",
            ],
            check=True,
        )
        return dest
