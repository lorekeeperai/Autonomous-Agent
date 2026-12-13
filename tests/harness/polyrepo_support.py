"""A three-repository estate served over `file://` and materialised by the real `ensure_corpus`,
its task, and a launch of the engine on it with every pre-spend seam faked."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness import multirepo
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV, Corpus, Member, ensure_corpus
from autonomous_agent.harness.task import Task
from tests.harness.preflight_fakes import stub_pre_spend_probes

CORPUS_NAME = "tiny-mojaloop"


TASK_ID = "tiny-mojaloop-task"


NEEDLE = "mojaloop"


#: Repository name -> the branch the store ingested it from; three different names on purpose.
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


class _Stop(Exception):
    """Raised by a re-faked step that must not be reached."""


def _stop(*args: object, **kwargs: object) -> None:
    raise _Stop


@dataclass(frozen=True)
class Polyrepo:
    """The fixture: the tmp cache (`AA_CORPUS_CACHE`), the corpus, the `file://` origins and each
    repository's first commit (the pin a 'moved pin' test starts from)."""

    cache: Path
    corpus: Corpus
    remotes: dict[str, Path]
    first: dict[str, str]

    @property
    def root(self) -> Path:
        return self.cache / self.corpus.name

    @property
    def env(self) -> dict[str, str]:
        return {CORPUS_CACHE_ENV: str(self.cache)}

    @property
    def dest(self) -> Path:
        """Where both entry points build the layout: beside the corpus root."""
        return multirepo.estate_dir(self.root, self.corpus.name)


@pytest.fixture
def polyrepo(tmp_path: Path) -> Polyrepo:
    remotes: dict[str, Path] = {}
    first: dict[str, str] = {}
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
        first[name] = _git("rev-parse", "HEAD", cwd=origin).strip()
        (origin / "README.md").write_text(f"# {name}\n", encoding="utf-8")
        _git("add", "-A", ".", cwd=origin)
        _git("commit", "-q", "-m", f"{name}: two", cwd=origin)
        sha = _git("rev-parse", "HEAD", cwd=origin).strip()
        pins.append(
            Member(name=name, clone_url=origin.as_uri(), branch=branch, pinned_sha=sha, kind="code")
        )
        remotes[name] = origin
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
    # The real recipe: one shallow clone per pin, detached at FETCH_HEAD, `pins.json` last.
    ensure_corpus(corpus, {CORPUS_CACHE_ENV: str(cache)})
    return Polyrepo(cache=cache, corpus=corpus, remotes=remotes, first=first)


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


def _benchmark_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--corpus",
        CORPUS_NAME,
        "--tasks",
        TASK_ID,
        "--arm",
        "a",
        "--skip-maven",
        "--run-id",
        "t",
        "--report",
        str(tmp_path / "r.md"),
        *extra,
    ]


def _prepare_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cache: Path, corpus: Corpus
) -> None:
    """The fixture corpus in the registry, its task in `TASKS`, the cache at `cache`, every
    pre-spend seam faked, no other MCP server, `ensure_corpus` a stop (the corpus is either present
    or must never be reached)."""
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, corpus)
    monkeypatch.setitem(abx_benchmark.TASKS, TASK_ID, _task())
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "ensure_corpus", _stop)
