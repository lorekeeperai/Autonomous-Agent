"""`--start-repo`: the start repository at launch.

The launch option names the start repository of every task of the run, so a registered task that
declares none can run multirepo. `resolve_start_repo` decides the effective task and layout before the
corpus is fetched; `start_repo_candidates` is the membership set (a polyrepo corpus's members, a mono
corpus's service directories at the pinned SHA); the override is recorded in `run-meta.json`
(`start_repo_override`) and in the deviations, and `_rerender` re-applies it.

Synthetic corpora only: a tmp mono git repository with `svc-*` directories, and the three-repository
polyrepo fixture of `tests/harness/polyrepo_support.py`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import SAMPLE_TASK
from tests.harness.polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    TASK_ID,
    Polyrepo,
    _benchmark_argv,
    _prepare_benchmark,
    _task,
    polyrepo,
)

_IDENTITY = {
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
        env={**os.environ, **_IDENTITY},
    ).stdout


def _plain_task() -> Task:
    return dataclasses.replace(SAMPLE_TASK, start_repo="")


# --- resolve_start_repo ------------------------------------------------------------------------


def test_no_override_leaves_task_and_layout_alone() -> None:
    task = _plain_task()
    got, layout, refusal = abx_benchmark.resolve_start_repo(task, None, None)
    assert (got, layout, refusal) == (task, None, None)


def test_override_sets_the_start_and_implies_multirepo() -> None:
    got, layout, refusal = abx_benchmark.resolve_start_repo(_plain_task(), "svc-a", None)
    assert refusal is None
    assert got.start_repo == "svc-a"
    assert layout == "multirepo"


def test_override_keeps_an_explicit_multirepo() -> None:
    _, layout, refusal = abx_benchmark.resolve_start_repo(_plain_task(), "svc-a", "multirepo")
    assert (layout, refusal) == ("multirepo", None)


def test_override_with_layout_mono_is_refused() -> None:
    _, _, refusal = abx_benchmark.resolve_start_repo(_plain_task(), "svc-a", "mono")
    assert refusal is not None
    assert "--start-repo" in refusal and "--layout mono" in refusal


def test_a_different_registered_start_is_refused() -> None:
    task = dataclasses.replace(_plain_task(), start_repo="svc-b")
    _, _, refusal = abx_benchmark.resolve_start_repo(task, "svc-a", None)
    assert refusal is not None
    assert "svc-b" in refusal and "svc-a" in refusal


def test_the_same_registered_start_is_accepted() -> None:
    task = dataclasses.replace(_plain_task(), start_repo="svc-a")
    got, layout, refusal = abx_benchmark.resolve_start_repo(task, "svc-a", None)
    assert refusal is None and got.start_repo == "svc-a" and layout == "multirepo"


# --- start_repo_candidates -----------------------------------------------------------------------


@pytest.fixture
def mono(tmp_path: Path) -> tuple[Corpus, Path]:
    root = tmp_path / "mono"
    root.mkdir()
    _git("init", "-q", "-b", "master", ".", cwd=root)
    for name in ("svc-a", "svc-b", "lib-x"):
        (root / name).mkdir()
        (root / name / "README.md").write_text(name + "\n", encoding="utf-8")
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "one", cwd=root)
    sha = _git("rev-parse", "HEAD", cwd=root).strip()
    (root / "svc-untracked").mkdir()  # in the working directory only: not a candidate
    corpus = Corpus(
        name="tiny-mono", clone_url="", branch="master", pinned_sha=sha, service_glob="svc-*"
    )
    return corpus, root


def test_mono_candidates_are_the_service_directories_at_the_pin(mono: tuple[Corpus, Path]) -> None:
    corpus, root = mono
    assert abx_benchmark.start_repo_candidates(corpus, root) == ["svc-a", "svc-b"]


def test_polyrepo_candidates_are_the_members(polyrepo: Polyrepo) -> None:  # noqa: F811
    assert abx_benchmark.start_repo_candidates(polyrepo.corpus, polyrepo.root) == [
        "alpha",
        "beta",
        "gamma",
    ]


def test_unknown_name_refusal_names_the_closest_candidates() -> None:
    refusal = abx_benchmark.start_repo_refusal("svc-aa", ["svc-a", "svc-b", "other"])
    assert refusal is not None
    assert "svc-aa" in refusal and "svc-a" in refusal
    assert abx_benchmark.start_repo_refusal("svc-a", ["svc-a", "svc-b"]) is None


# --- the run --------------------------------------------------------------------------------------


def _unstarted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture task with its `start_repo` removed: the shape of a registered task that declares
    none, which only the launch option can run multirepo."""
    monkeypatch.setitem(abx_benchmark.TASKS, TASK_ID, dataclasses.replace(_task(), start_repo=""))


def test_without_the_option_a_task_without_start_cannot_run_multirepo(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    _unstarted(monkeypatch)
    assert abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run")) == 2
    assert "declares no start_repo" in capsys.readouterr().err


def test_dry_run_with_the_option_records_the_override(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    _unstarted(monkeypatch)

    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run", "--start-repo", "beta"))

    assert code == 4
    meta = json.loads((tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text("utf-8"))
    assert meta["layout"] == "multirepo"
    assert meta["start_repo_override"] == {"name": "beta", "source": "cli"}
    assert any(
        d.startswith(abx_benchmark.START_REPO_OVERRIDE_DEVIATION_PREFIX) for d in meta["deviations"]
    )
    assert any("`beta`" in d for d in meta["deviations"])


def test_an_unknown_start_repo_is_refused_before_any_probe(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    _unstarted(monkeypatch)

    def _never(*a: object, **k: object) -> None:
        raise AssertionError("a probe ran before the refusal")

    monkeypatch.setattr(abx_benchmark, "canary_preflight", _never)
    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run", "--start-repo", "alphaa"))
    assert code == 2
    err = capsys.readouterr().err
    assert "alphaa" in err and "alpha" in err
    assert not (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).exists()


def test_layout_mono_with_the_option_is_refused(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    _unstarted(monkeypatch)
    code = abx_benchmark.main(
        _benchmark_argv(tmp_path, "--dry-run", "--start-repo", "beta", "--layout", "mono")
    )
    assert code == 2
    assert "--layout mono" in capsys.readouterr().err
