"""A three-repository Node estate served over `file://` and materialised by the real
`ensure_corpus`, and its task, for tests of the gate's selection."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV, Corpus, Member, ensure_corpus
from autonomous_agent.harness.task import Task

CORPUS_NAME = "tiny-node-gate"


TASK_ID = "tiny-node-gate-task"


NEEDLE = "mojaloop"


REPOS: tuple[tuple[str, str], ...] = (("alpha", "main"), ("beta", "master"), ("gamma", "develop"))


_GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT_IDENTITY},
    ).stdout


@dataclass(frozen=True)
class Polyrepo:
    """The fixture: the tmp cache (`AA_CORPUS_CACHE`) and the corpus materialised in it."""

    cache: Path
    corpus: Corpus

    @property
    def root(self) -> Path:
        return self.cache / self.corpus.name


@pytest.fixture
def polyrepo(tmp_path: Path) -> Polyrepo:
    pins: list[Member] = []
    for name, branch in REPOS:
        origin = tmp_path / "remotes" / name
        origin.mkdir(parents=True)
        _git("init", "-q", "-b", branch, ".", cwd=origin)
        (origin / "package.json").write_text(
            json.dumps({"name": f"@mojaloop/{name}", "version": "1.0.0"}) + "\n", encoding="utf-8"
        )
        _git("add", "-A", ".", cwd=origin)
        _git("commit", "-q", "-m", f"{name}: one", cwd=origin)
        sha = _git("rev-parse", "HEAD", cwd=origin).strip()
        pins.append(
            Member(name=name, clone_url=origin.as_uri(), branch=branch, pinned_sha=sha, kind="code")
        )
    corpus = Corpus(
        name=CORPUS_NAME,
        clone_url="",
        branch="",
        pinned_sha="",
        kind="polyrepo",
        toolchain="node",
        members=tuple(pins),
        needle=NEEDLE,
    )
    cache = tmp_path / "cache"
    ensure_corpus(corpus, {CORPUS_CACHE_ENV: str(cache)})
    return Polyrepo(cache=cache, corpus=corpus)


def _task() -> Task:
    return Task(
        id=TASK_ID,
        title="Cap the entries a customer may hold in one list",
        prompt="Customers may hold at most twenty entries in a list; say so when one more is refused.",
        hypothesis="Prediction. Every arm changes the one repository that owns the list.",
        corpus=CORPUS_NAME,
        start_repo="alpha",
        expect_touched=("alpha",),
    )
