"""Launches both agent arms on a recording process runner and returns the argv each was given."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.task import Task


def _argvs_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[str]]:
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(list(argv))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    # The arm launches in a container; the runtime, the trial's credentials, the store key and the
    # store identity are injected so nothing here reaches a daemon or a credential chain.
    contained: dict[str, Any] = {
        "runtime": "docker",
        "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        "env": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
        "store_credentials": {
            "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREEXAMPLE",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
        },
    }
    abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "b.jsonl", tmp_path / "mcp.json", "m", 5, **contained
    )
    abx_harness.run_agent_arm(task, tmp_path, tmp_path / "a.jsonl", None, "m", 5, **contained)
    b_argv, a_argv = seen
    return b_argv, a_argv
