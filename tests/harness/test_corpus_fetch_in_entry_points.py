"""Both entry points fetch an absent or stale polyrepo corpus themselves, before any probe.

`abx_benchmark._run_task` and `abx_harness.main` test `corpus_present(corpus, root)`: a polyrepo
corpus that is absent or whose `pins.json` differs is fetched by `ensure_corpus` right there (the
shallow clones at recorded SHAs are the harness's own derived state), a failed fetch is a
named exit 2 with no run directory, and the mono corpus is refused, never fetched. Nothing here
reaches the network: `ensure_corpus` is a recorder that builds the fixture layout, the six pre-spend
seams are faked (`stub_pre_spend_probes`, enforced by `test_preflight_fakes.py`), and the step right
after the fetch is re-faked to raise `_Stop` so the order is proved rather than assumed.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.corpus import (
    CORPUS_CACHE_ENV,
    PINS_FILENAME,
    Corpus,
    Member,
)
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task
from tests.harness.preflight_fakes import stub_pre_spend_probes

CORPUS_NAME = "tiny"
TASK_ID = "tiny-task"

PINS = (
    Member(
        name="alpha",
        clone_url="https://example.test/org/alpha",
        branch="main",
        pinned_sha="a" * 40,
        kind="code",
    ),
    Member(
        name="beta",
        clone_url="https://example.test/org/beta",
        branch="main",
        pinned_sha="b" * 40,
        kind="code",
    ),
)
TINY = Corpus(
    name=CORPUS_NAME,
    clone_url="",
    branch="",
    pinned_sha="",
    kind="polyrepo",
    toolchain="node",
    members=PINS,
    needle="@tiny/",
)

MONO_REFUSAL_HEAD = "corpus not found at "
MONO_REFUSAL_TAIL = ". Set LOREKEEPER_CORPUS_DIR and fetch it."
HARNESS_REFUSAL_TAIL = (
    ". Set LOREKEEPER_CORPUS_DIR and fetch it - the sibling Lorekeeper benchmark and "
    "`pytest -m corpus` both populate the same cache."
)


class _Stop(Exception):
    """Raised by the re-faked step right after the corpus check: the fetch came first."""


def _stop(*args: object, **kwargs: object) -> None:
    raise _Stop


def _tiny_task() -> Task:
    return dataclasses.replace(
        SAMPLE_TASK,
        id=TASK_ID,
        corpus=CORPUS_NAME,
        start_repo="alpha",
        expect_touched=("alpha",),
        modules=(),
        invariant="",
    )


def _layout(root: Path, corpus: Corpus, pins: dict[str, str] | None = None) -> None:
    """The fixture layout `ensure_corpus` would leave: one `.git` per pin and `pins.json`."""
    for pin in corpus.members:
        (root / pin.name / ".git").mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / PINS_FILENAME).write_text(
        json.dumps({p.name: p.pinned_sha for p in corpus.members} if pins is None else pins),
        encoding="utf-8",
    )


class _Recorder:
    """A stand-in `ensure_corpus`: records the corpus, builds the layout (or raises)."""

    def __init__(self, root: Path, *, error: RuntimeError | None = None) -> None:
        self.root = root
        self.error = error
        self.calls: list[Corpus] = []

    def __call__(self, corpus: Corpus, env: dict[str, str] | None = None) -> Path:
        self.calls.append(corpus)
        if self.error is not None:
            raise self.error
        _layout(self.root, corpus)
        return self.root


def _benchmark_argv(task_id: str, tmp_path: Path, *, corpus: str = CORPUS_NAME) -> list[str]:
    return [
        "--corpus",
        corpus,
        "--tasks",
        task_id,
        "--arm",
        "a",
        "--skip-maven",
        "--run-id",
        "t",
        "--report",
        str(tmp_path / "r.md"),
    ]


def _prepare_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, error: RuntimeError | None = None
) -> tuple[_Recorder, Path]:
    """The fixture corpus in the registry, its task in `TASKS`, the cache in `tmp_path`, every
    pre-spend seam faked, `ensure_corpus` a recorder. Returns the recorder and the corpus root."""
    cache = tmp_path / "cache"
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, TINY)
    monkeypatch.setitem(abx_benchmark.TASKS, TASK_ID, _tiny_task())
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    stub_pre_spend_probes(monkeypatch)
    recorder = _Recorder(cache / CORPUS_NAME, error=error)
    monkeypatch.setattr(abx_benchmark, "ensure_corpus", recorder)
    return recorder, cache / CORPUS_NAME


def test_abx_benchmark_fetches_an_absent_polyrepo_corpus_before_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, root = _prepare_benchmark(tmp_path, monkeypatch)
    monkeypatch.setattr(abx_benchmark, "canary_preflight", _stop)
    assert not root.exists()

    with pytest.raises(_Stop):
        abx_benchmark.main(_benchmark_argv(TASK_ID, tmp_path))

    assert recorder.calls == [TINY], "ensure_corpus saw the selected corpus, once"
    assert (root / PINS_FILENAME).is_file()
    err = capsys.readouterr().err
    assert f"corpus tiny: fetching 2 repositories into {root}" in err
    assert MONO_REFUSAL_HEAD not in err


def test_abx_benchmark_fetches_a_stale_polyrepo_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, root = _prepare_benchmark(tmp_path, monkeypatch)
    _layout(root, TINY, pins={"alpha": "a" * 40, "beta": "c" * 40})
    monkeypatch.setattr(abx_benchmark, "canary_preflight", _stop)

    with pytest.raises(_Stop):
        abx_benchmark.main(_benchmark_argv(TASK_ID, tmp_path))

    assert recorder.calls == [TINY]
    assert json.loads((root / PINS_FILENAME).read_text(encoding="utf-8")) == {
        p.name: p.pinned_sha for p in PINS
    }
    assert f"corpus tiny: fetching 2 repositories into {root}" in capsys.readouterr().err


def test_abx_benchmark_skips_the_fetch_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, root = _prepare_benchmark(tmp_path, monkeypatch)
    _layout(root, TINY)
    monkeypatch.setattr(abx_benchmark, "canary_preflight", _stop)

    with pytest.raises(_Stop):
        abx_benchmark.main(_benchmark_argv(TASK_ID, tmp_path))

    assert recorder.calls == []
    assert "fetching" not in capsys.readouterr().err


def test_abx_benchmark_keeps_the_mono_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, _root = _prepare_benchmark(tmp_path, monkeypatch)
    monkeypatch.setattr(abx_benchmark, "canary_preflight", _stop)
    register_sample_task(monkeypatch)
    mono_root = tmp_path / "cache" / SAMPLE_CORPUS.name
    assert not (mono_root / ".git").exists()

    # A CLI id must be registered.
    code = abx_benchmark.main(_benchmark_argv(SAMPLE_TASK.id, tmp_path, corpus=SAMPLE_CORPUS.name))

    assert code == abx_benchmark.EXIT_PREFLIGHT == 2
    err = capsys.readouterr().err
    assert f"{MONO_REFUSAL_HEAD}{mono_root}{MONO_REFUSAL_TAIL}" in err
    assert "fetching" not in err
    assert recorder.calls == [], "the mono corpus is the operator's to fetch"
    assert not (tmp_path / "runs").exists(), "a refused run writes no run directory"


def test_abx_benchmark_exits_2_when_the_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failure = RuntimeError(
        "corpus tiny: beta could not be fetched at bbbbbbbbbbbb from https://example.test/org/beta: "
        "fatal: remote error: upload-pack: not our ref"
    )
    recorder, root = _prepare_benchmark(tmp_path, monkeypatch, error=failure)
    monkeypatch.setattr(abx_benchmark, "canary_preflight", _stop)

    code = abx_benchmark.main(_benchmark_argv(TASK_ID, tmp_path))

    assert code == abx_benchmark.EXIT_PREFLIGHT == 2
    err = capsys.readouterr().err
    assert f"corpus tiny: fetching 2 repositories into {root}" in err
    assert str(failure) in err
    assert recorder.calls == [TINY]
    assert not (root / PINS_FILENAME).exists()
    assert not (tmp_path / "runs").exists(), "a failed fetch writes no run directory"


# --- abx_harness.main ---------------------------------------------------------------------------------


def _prepare_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, task: Task, corpus: Corpus
) -> tuple[_Recorder, Path]:
    cache = tmp_path / "cache"
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(cache))
    monkeypatch.setattr(abx_harness, "get_task", lambda task_id: task)
    monkeypatch.setattr(abx_harness, "get_corpus", lambda name="": corpus)
    recorder = _Recorder(cache / corpus.name)
    monkeypatch.setattr(abx_harness, "ensure_corpus", recorder)
    monkeypatch.setattr(abx_harness, "missing_scorer", _stop)
    return recorder, cache / corpus.name


def test_abx_harness_fetches_an_absent_polyrepo_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, root = _prepare_harness(tmp_path, monkeypatch, task=_tiny_task(), corpus=TINY)

    with pytest.raises(_Stop):
        abx_harness.main(["--task", TASK_ID, "--corpus", CORPUS_NAME, "--arm", "b", "--skip-maven"])

    assert recorder.calls == [TINY], "the fetch happened before the scorer check"
    assert (root / PINS_FILENAME).is_file()
    assert f"corpus tiny: fetching 2 repositories into {root}" in capsys.readouterr().err


def test_abx_harness_skips_the_fetch_when_present_and_exits_2_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, root = _prepare_harness(tmp_path, monkeypatch, task=_tiny_task(), corpus=TINY)
    _layout(root, TINY)
    with pytest.raises(_Stop):
        abx_harness.main(["--task", TASK_ID, "--corpus", CORPUS_NAME, "--arm", "b", "--skip-maven"])
    assert recorder.calls == []
    assert "fetching" not in capsys.readouterr().err

    recorder.error = RuntimeError(
        "corpus tiny: alpha could not be fetched at aaaaaaaaaaaa from u: x"
    )
    (root / PINS_FILENAME).unlink()
    code = abx_harness.main(
        ["--task", TASK_ID, "--corpus", CORPUS_NAME, "--arm", "b", "--skip-maven"]
    )
    assert code == 2
    assert str(recorder.error) in capsys.readouterr().err


def test_abx_harness_keeps_the_mono_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    recorder, root = _prepare_harness(tmp_path, monkeypatch, task=SAMPLE_TASK, corpus=SAMPLE_CORPUS)
    assert not (root / ".git").exists()

    code = abx_harness.main(["--task", SAMPLE_TASK.id, "--arm", "b", "--skip-maven"])

    assert code == 2
    err = capsys.readouterr().err
    assert f"{MONO_REFUSAL_HEAD}{root}{HARNESS_REFUSAL_TAIL}" in err
    assert "fetching" not in err
    assert recorder.calls == []


def test_fixture_task_and_corpus_are_hermetic() -> None:
    """The fixture never reaches a registry entry the operator's runs read."""
    task = _tiny_task()
    assert task.corpus == CORPUS_NAME and task.start_repo == "alpha"
    assert CORPUS_NAME not in corpus_module.REGISTRY
    assert TASK_ID not in abx_benchmark.TASKS
    assert isinstance(_Recorder(Path("/nowhere")).calls, list)
    assert all(isinstance(p, Member) for p in TINY.members)
