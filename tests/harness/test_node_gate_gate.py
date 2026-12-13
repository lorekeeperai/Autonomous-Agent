"""Tests for the gate half of `autonomous_agent/harness/node_gate.py`:
`baseline_outcomes_node`, `run_node_gate`, `baseline_cache_path`, `_copy_tree`.

A baseline is one repository's outcomes at its pin, computed lazily from a clone that is removed
afterwards and cached at `cache_dir/node-baseline-<repo>-<sha12>-v4.json` whatever its `source`; a
timeout or an install failure raises `maven.BaselineUnusable` and caches nothing.
The gate copies each arm
clone to `gate_dir/<repo>/` without `.git`/`node_modules`, runs it, and fills a `maven.GateResult`
whose `by_service` keys are repository names and whose ids carry `<repo>::<suite>::<name>`.

Hermetic: `run_repo` is replaced by a recorder that answers canned `RepoRun`s and writes canned
reports into the copy it was handed; the corpus root holds tiny git repositories built in
`tmp_path`, so `make_clone` is the real one over local paths. No docker, no network, no npm.

Fixture polyrepo: `alpha` reports TAP on stdout (`fixtures/node_reports/tape.tap`: two passing
assertions, one failing); `beta` writes a JUnit file with two passing cases. Against a baseline
where `alpha::tap::pause bank > should be truthy` passed and `beta::quotes handlers POST::returns
202` failed, the gate reads one regression and one newly passing test.

An unusable verdict is
also *remembered for the run*: `baseline_outcomes_node(..., memory=BaselineMemory())` raises the
remembered `BaselineUnusable` on the second request for the same `(repository, sha12,
environment_fingerprint)` without a second install, and still writes nothing to the cache.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import maven, node_gate
from autonomous_agent.harness.corpus import Member
from autonomous_agent.harness.maven import LOCAL_RUNTIME, BaselineUnusable, GateResult
from autonomous_agent.harness.node_gate import (
    BUILT_NO_TESTS,
    BUILT_TIMEOUT,
    BaselineMemory,
    RepoRun,
    RunPlan,
    baseline_cache_path,
    baseline_outcomes_node,
    environment_fingerprint,
    run_node_gate,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "node_reports"
TAPE = (FIXTURES / "tape.tap").read_text(encoding="utf-8")

#: beta's report: two passing cases, so the polyrepo reads `5 tests; 1 failing` with alpha's three.
BETA_JUNIT = """\
<?xml version="1.0" encoding="UTF-8"?>
<testsuites name="jest tests" tests="2" failures="0">
  <testsuite name="quotes handlers" tests="2" failures="0">
    <testcase classname="quotes handlers POST" name="returns 202" time="0.012"/>
    <testcase classname="quotes handlers POST" name="rejects a paused bank" time="0.005"/>
  </testsuite>
</testsuites>
"""

ALPHA_TRUTHY = "alpha::tap::pause bank > should be truthy"
ALPHA_EQUAL = "alpha::tap::pause bank > should be equal"
ALPHA_INNER = "alpha::tap::inner > inner ok"
BETA_202 = "beta::quotes handlers POST::returns 202"
BETA_PAUSED = "beta::quotes handlers POST::rejects a paused bank"

#: What the fixture polyrepo passed and failed at its pins.
BASELINES: dict[str, dict[str, str]] = {
    "alpha": {ALPHA_EQUAL: "pass", ALPHA_TRUTHY: "pass", ALPHA_INNER: "pass"},
    "beta": {BETA_202: "fail", BETA_PAUSED: "pass"},
}

ENTRY_KEYS = {
    "built",
    "compiled",
    "tests",
    "failures",
    "regressions",
    "newly_passing",
    "source",
    "elapsed_s",
    "install",
}

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}

TEST_SCRIPTS = {"test:unit": "tape 'test/unit/**/*.test.js'", "test": "npm run test:unit"}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout.strip()


def _manifest(directory: Path, name: str, scripts: dict[str, str] | None) -> None:
    manifest: dict[str, Any] = {"name": f"@tiny/{name}", "version": "1.0.0"}
    if scripts is not None:
        manifest["scripts"] = scripts
    (directory / "package.json").write_text(json.dumps(manifest), encoding="utf-8")


def _corpus_repo(root: Path, name: str, scripts: dict[str, str] | None = None) -> Member:
    """`root/<name>`: one commit holding a `package.json`; the pin is that commit."""
    path = root / name
    path.mkdir(parents=True)
    _git("init", "-q", "-b", "main", ".", cwd=path)
    _manifest(path, name, TEST_SCRIPTS if scripts is None else scripts)
    _git("add", "package.json", cwd=path)
    _git("commit", "-q", "-m", "pin", cwd=path)
    sha = _git("rev-parse", "HEAD", cwd=path)
    return Member(
        name=name,
        clone_url=f"https://example.invalid/{name}",
        branch="main",
        pinned_sha=sha,
        kind="code",
    )


def _arm_clone(
    root: Path, name: str, *, scripts: dict[str, str] | None = None, node_modules: bool = False
) -> Path:
    """What an arm leaves: a tree with a `.git/` directory and, when asked, a `node_modules/`."""
    path = root / name
    (path / ".git").mkdir(parents=True)
    (path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (path / "src").mkdir()
    (path / "src" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    _manifest(path, name, TEST_SCRIPTS if scripts is None else scripts)
    if node_modules:
        (path / "node_modules" / "left").mkdir(parents=True)
        (path / "node_modules" / "left" / "index.js").write_text("", encoding="utf-8")
    return path


@dataclass
class Canned:
    """One repository's canned run: what `RepoRun` to answer and what to leave in the tree."""

    stdout: str = "all green\n"
    exit_code: int | None = 0
    elapsed_s: float = 1.5
    installed: bool = True
    timed_out: bool = False
    junit: str | None = None
    make_node_modules: bool = True
    #: The install path the canned run reports (`RepoRun.install_how`).
    install_how: str = "ci"


@dataclass
class Call:
    repo_dir: Path
    plan: RunPlan
    runtime: str
    npm_cache: Path
    timeout_s: int
    #: Observed at call time: did the copy carry `.git` or `node_modules` when the run started?
    had_git: bool = False
    had_node_modules: bool = False


def _repo_of(repo_dir: Path) -> str:
    """The repository a run directory stands for: the gate copy's name, or the repository inside a
    baseline clone's ``node-baseline-wt-<repo>-<sha12>`` name."""
    name = repo_dir.name
    if name.startswith("node-baseline-wt-"):
        return name.removeprefix("node-baseline-wt-").rsplit("-", 1)[0]
    return name


@dataclass
class FakeRunner:
    """`node_gate.run_repo` replaced: records every call, writes the canned report into the tree
    it was handed (as a real test run would), creates `node_modules/` as an install would."""

    canned: dict[str, Canned]
    calls: list[Call] = field(default_factory=list)

    def __call__(
        self,
        repo_dir: Path,
        plan: RunPlan,
        runtime: str,
        npm_cache: Path,
        timeout_s: int = node_gate.DEFAULT_NODE_TIMEOUT_S,
    ) -> RepoRun:
        self.calls.append(
            Call(
                repo_dir,
                plan,
                runtime,
                npm_cache,
                timeout_s,
                had_git=(repo_dir / ".git").exists(),
                had_node_modules=(repo_dir / "node_modules").exists(),
            )
        )
        spec = self.canned[_repo_of(repo_dir)]
        if spec.make_node_modules:
            (repo_dir / "node_modules" / "tape").mkdir(parents=True, exist_ok=True)
        if spec.junit is not None:
            results = repo_dir / "test" / "results"
            results.mkdir(parents=True, exist_ok=True)
            (results / "junit.xml").write_text(spec.junit, encoding="utf-8")
        return RepoRun(
            exit_code=spec.exit_code,
            stdout=spec.stdout,
            elapsed_s=spec.elapsed_s,
            installed=spec.installed,
            timed_out=spec.timed_out,
            install_how=spec.install_how,
        )

    @property
    def names(self) -> list[str]:
        return [_repo_of(call.repo_dir) for call in self.calls]


def _install(monkeypatch: pytest.MonkeyPatch, canned: dict[str, Canned]) -> FakeRunner:
    fake = FakeRunner(canned)
    monkeypatch.setattr(node_gate, "run_repo", fake)
    return fake


def _baseline_for(name: str) -> dict[str, str]:
    return dict(BASELINES[name])


# --- baseline_outcomes_node -----------------------------------------------------------------------


def test_baseline_is_cached_by_repo_and_sha12(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    fake = _install(monkeypatch, {"alpha": Canned(stdout=TAPE, exit_code=1)})

    first = baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60
    )

    expected = {ALPHA_EQUAL: "pass", ALPHA_TRUTHY: "fail", ALPHA_INNER: "pass"}
    assert first == expected
    cache = cache_dir / f"node-baseline-alpha-{pin.pinned_sha[:12]}-v4.json"
    assert baseline_cache_path(cache_dir, pin) == cache
    assert cache.is_file()
    assert json.loads(cache.read_text(encoding="utf-8")) == expected
    assert fake.names == ["alpha"]
    clone = cache_dir / f"node-baseline-wt-alpha-{pin.pinned_sha[:12]}"
    assert fake.calls[0].repo_dir == clone.resolve()
    assert fake.calls[0].plan.test == "npm run test:unit"
    assert fake.calls[0].timeout_s == 60
    assert not clone.exists()

    second = baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60
    )

    assert second == expected
    assert fake.names == ["alpha"], "a cached baseline runs nothing"
    assert not clone.exists()


def test_baseline_exit_code_pseudo_test_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    _install(monkeypatch, {"alpha": Canned(stdout="all green\n", exit_code=0)})

    result = baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60
    )

    assert result == {"alpha::test::exit": "pass"}
    cache = baseline_cache_path(cache_dir, pin)
    assert json.loads(cache.read_text(encoding="utf-8")) == {"alpha::test::exit": "pass"}


def test_baseline_timeout_raises_and_caches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    _install(
        monkeypatch,
        {"alpha": Canned(stdout="TAP version 13\n", exit_code=None, timed_out=True)},
    )

    with pytest.raises(BaselineUnusable) as excinfo:
        baseline_outcomes_node(corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 7)

    message = str(excinfo.value)
    assert "alpha" in message
    assert "timed out after 7s" in message
    assert "nothing was cached" in message
    assert list(cache_dir.glob("node-baseline-*.json")) == []
    assert not (cache_dir / f"node-baseline-wt-alpha-{pin.pinned_sha[:12]}").exists()


def test_baseline_install_failure_raises_and_caches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    _install(
        monkeypatch,
        {
            "alpha": Canned(
                stdout="npm ERR! code ERESOLVE\nnpm ERR! unable to resolve dependency tree\n",
                exit_code=1,
                installed=False,
                make_node_modules=False,
            )
        },
    )

    with pytest.raises(BaselineUnusable) as excinfo:
        baseline_outcomes_node(corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60)

    message = str(excinfo.value)
    assert "alpha" in message
    assert "install" in message
    assert "exit 1" in message
    assert "ERESOLVE" in message, "the stdout tail is in the message"
    assert list(cache_dir.glob("node-baseline-*.json")) == []
    assert not (cache_dir / f"node-baseline-wt-alpha-{pin.pinned_sha[:12]}").exists()


def test_baseline_of_a_repo_without_tests_is_empty_and_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "docs", scripts={"lint": "eslint ."})
    cache_dir = tmp_path / "_baselines"
    fake = _install(monkeypatch, {})

    result = baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60
    )

    assert result == {}
    assert fake.calls == []
    assert json.loads(baseline_cache_path(cache_dir, pin).read_text(encoding="utf-8")) == {}
    assert not (cache_dir / f"node-baseline-wt-docs-{pin.pinned_sha[:12]}").exists()


# --- BaselineMemory -------------------------------------------------------------------------------


def _ask(
    corpus_root: Path,
    member: Member,
    cache_dir: Path,
    npm: Path,
    memory: BaselineMemory | None,
    *,
    runtime: str = LOCAL_RUNTIME,
    timeout_s: int = 7,
) -> dict[str, str]:
    return baseline_outcomes_node(
        corpus_root, member, cache_dir, runtime, npm, timeout_s, memory=memory
    )


def test_baseline_memory_remembers_an_install_failure_for_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first request installs once and raises; the second
    raises the remembered verdict - its text starts `remembered` and quotes the first message - and
    the runner is not called again. A timeout is remembered the same way. A usable baseline is
    cached in the file and leaves the memory alone, and no `_baselines` file ever holds a verdict.
    """
    corpus_root = tmp_path / "corpus"
    alpha = _corpus_repo(corpus_root, "alpha")
    beta = _corpus_repo(corpus_root, "beta")
    gamma = _corpus_repo(corpus_root, "gamma")
    cache_dir = tmp_path / "_baselines"
    npm = tmp_path / ".npm"
    fake = _install(
        monkeypatch,
        {
            "alpha": Canned(
                stdout="npm ERR! code ERESOLVE\nnpm ERR! unable to resolve dependency tree\n",
                exit_code=1,
                installed=False,
                make_node_modules=False,
            ),
            "beta": Canned(stdout="TAP version 13\n", exit_code=None, timed_out=True),
            "gamma": Canned(stdout=TAPE, exit_code=1),
        },
    )
    memory = BaselineMemory()
    assert len(memory) == 0

    # One install attempt; the verdict is remembered, not cached.
    with pytest.raises(BaselineUnusable) as first:
        _ask(corpus_root, alpha, cache_dir, npm, memory)
    first_message = str(first.value)
    assert fake.names == ["alpha"]
    assert len(memory) == 1
    assert "ERESOLVE" in first_message and "exit 1" in first_message
    assert not first_message.startswith("remembered")

    # The second request for the same repository, pin and environment: remembered, quoted, no run.
    with pytest.raises(BaselineUnusable) as second:
        _ask(corpus_root, alpha, cache_dir, npm, memory)
    second_message = str(second.value)
    assert fake.names == ["alpha"], "the runner is not called again"
    assert second_message.startswith("remembered")
    assert first_message in second_message, "the original verdict is quoted verbatim"
    assert "alpha" in second_message
    assert len(memory) == 1, "a remembered refusal adds nothing"
    assert not (cache_dir / f"node-baseline-wt-alpha-{alpha.pinned_sha[:12]}").exists()

    # A timeout is remembered the same way.
    with pytest.raises(BaselineUnusable) as timed:
        _ask(corpus_root, beta, cache_dir, npm, memory)
    with pytest.raises(BaselineUnusable) as timed_again:
        _ask(corpus_root, beta, cache_dir, npm, memory)
    assert fake.names == ["alpha", "beta"]
    assert "timed out after 7s" in str(timed.value)
    assert str(timed_again.value).startswith("remembered")
    assert str(timed.value) in str(timed_again.value)
    assert len(memory) == 2
    assert list(cache_dir.glob("node-baseline-*.json")) == [], "a verdict is never cached"

    # A usable baseline: cached in the file, the memory untouched.
    expected = {
        "gamma::tap::pause bank > should be equal": "pass",
        "gamma::tap::pause bank > should be truthy": "fail",
        "gamma::tap::inner > inner ok": "pass",
    }
    assert _ask(corpus_root, gamma, cache_dir, npm, memory) == expected
    assert _ask(corpus_root, gamma, cache_dir, npm, memory) == expected
    assert fake.names == ["alpha", "beta", "gamma"], "the cache file answers the second request"
    assert list(cache_dir.glob("node-baseline-*.json")) == [baseline_cache_path(cache_dir, gamma)]
    assert len(memory) == 2

    # Without a memory nothing is remembered: every request installs again.
    with pytest.raises(BaselineUnusable) as bare:
        _ask(corpus_root, alpha, cache_dir, npm, None)
    assert fake.names == ["alpha", "beta", "gamma", "alpha"]
    assert not str(bare.value).startswith("remembered")


def test_baseline_memory_is_keyed_by_environment_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key is `(repository, sha12, environment_fingerprint(runtime, npm_cache, env))`, so a
    verdict never outlives the environment that produced it:
    a different runtime or `PATH` is a new question and runs again. The fingerprint
    is 12 hex, deterministic, and `env=None` reads this process's environment.
    The package-cache path is not in it - an early baseline's own cache is the same question.
    """
    npm = tmp_path / ".npm"
    env = {"PATH": "/usr/bin:/bin"}
    fp = environment_fingerprint(LOCAL_RUNTIME, npm, env)
    assert re.fullmatch(r"[0-9a-f]{12}", fp), fp
    assert fp == environment_fingerprint(LOCAL_RUNTIME, npm, dict(env)), "deterministic"
    assert fp != environment_fingerprint("docker", npm, env), "the runtime is in the key"
    assert fp == environment_fingerprint(LOCAL_RUNTIME, tmp_path / "other-npm", env)
    assert fp != environment_fingerprint(LOCAL_RUNTIME, npm, {"PATH": "/opt/x/bin:/usr/bin:/bin"})
    monkeypatch.setenv("PATH", env["PATH"])
    assert environment_fingerprint(LOCAL_RUNTIME, npm) == fp, "env=None reads os.environ"

    # The memory itself: a small keyed store.
    memory = BaselineMemory()
    key = ("alpha", "a" * 12, fp)
    assert memory.recall(key) is None
    memory.remember(key, "the baseline install of alpha failed")
    assert memory.recall(key) == "the baseline install of alpha failed"
    assert memory.recall(("alpha", "a" * 12, "0" * 12)) is None, "another fingerprint, no verdict"
    assert len(memory) == 1

    # Through `baseline_outcomes_node`: the same repository and pin under another environment runs
    # again - and is remembered under its own key.
    corpus_root = tmp_path / "corpus"
    alpha = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    fake = _install(
        monkeypatch,
        {
            "alpha": Canned(
                stdout="npm ERR!\n", exit_code=1, installed=False, make_node_modules=False
            )
        },
    )
    memory = BaselineMemory()
    with pytest.raises(BaselineUnusable):
        _ask(corpus_root, alpha, cache_dir, npm, memory)
    with pytest.raises(BaselineUnusable) as other_cache:
        _ask(corpus_root, alpha, cache_dir, tmp_path / "other-npm", memory)
    assert fake.names == ["alpha"], "AA-663: another cache path is the same fingerprint"
    assert str(other_cache.value).startswith("remembered")
    monkeypatch.setenv("PATH", "/opt/fixed/bin:" + env["PATH"])
    with pytest.raises(BaselineUnusable) as other_path:
        _ask(corpus_root, alpha, cache_dir, npm, memory)
    assert fake.names == ["alpha", "alpha"], "another PATH is another fingerprint"
    assert not str(other_path.value).startswith("remembered")
    with pytest.raises(BaselineUnusable) as remembered:
        _ask(corpus_root, alpha, cache_dir, npm, memory)
    assert fake.names == ["alpha", "alpha"], "the same environment again is remembered"
    assert str(remembered.value).startswith("remembered")
    assert len(memory) == 2
    assert list(cache_dir.glob("node-baseline-*.json")) == []


# --- run_node_gate --------------------------------------------------------------------------------


def _polyrepo(tmp_path: Path) -> tuple[dict[str, Path], dict[str, Member]]:
    """The arm's two clones and their pins (the pins' repositories are not needed by the gate)."""
    arm = tmp_path / "wt-a-1"
    repos = {
        "alpha": _arm_clone(arm, "alpha", node_modules=True),
        "beta": _arm_clone(arm, "beta", scripts={"test:junit": "jest --reporters=jest-junit"}),
    }
    pins = {
        name: Member(
            name=name,
            clone_url=f"https://example.invalid/{name}",
            branch="main",
            pinned_sha="a" * 40,
            kind="code",
        )
        for name in repos
    }
    return repos, pins


def _run(
    tmp_path: Path,
    repos: dict[str, Path],
    pins: dict[str, Member],
    baseline_for: Any = _baseline_for,
    runtime: str | None = LOCAL_RUNTIME,
    progress: Any = None,
) -> GateResult:
    return run_node_gate(
        repos,
        pins,
        baseline_for,
        tmp_path / "gate-a-1",
        runtime,
        tmp_path / ".npm",
        90,
        progress=progress,
    )


TWO_REPOS = {
    "alpha": Canned(stdout=TAPE, exit_code=0, elapsed_s=1.5),
    "beta": Canned(
        stdout="jest-junit wrote test/results/junit.xml\n", junit=BETA_JUNIT, elapsed_s=2.25
    ),
}


def test_run_node_gate_reports_one_regression_and_one_newly_passing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    fake = _install(monkeypatch, dict(TWO_REPOS))

    g = _run(tmp_path, repos, pins)

    assert g.ran is True
    assert g.compiled is True
    assert g.regressions == [ALPHA_TRUTHY]
    assert g.newly_passing == [BETA_202]
    assert g.no_regressions is False
    assert set(g.by_service) == {"alpha", "beta"}
    alpha, beta = g.by_service["alpha"], g.by_service["beta"]
    # The row with a failing test also names it,
    # ... and what each failing id did at the baseline.
    assert set(alpha) == ENTRY_KEYS | {"failing_ids", "baseline_of"} and set(beta) == ENTRY_KEYS
    assert alpha["baseline_of"] == {ALPHA_TRUTHY: "pass"}
    assert alpha["failing_ids"] == [ALPHA_TRUTHY]
    assert alpha["built"] == maven.BUILT_SUCCESS and beta["built"] == maven.BUILT_SUCCESS
    assert alpha["compiled"] is True and beta["compiled"] is True
    assert alpha["source"] == "tap" and beta["source"] == "junit"
    assert alpha["elapsed_s"] == 1.5 and beta["elapsed_s"] == 2.25
    assert (alpha["tests"], alpha["failures"]) == (3, 1)
    assert (beta["tests"], beta["failures"]) == (2, 0)
    assert alpha["regressions"] == [ALPHA_TRUTHY] and alpha["newly_passing"] == []
    assert beta["regressions"] == [] and beta["newly_passing"] == [BETA_202]
    assert (g.tests_total, g.current_failures, g.baseline_failures) == (5, 1, 1)
    assert g.summary == "2 repositories; 5 tests; 1 failing; 1 regressions"
    assert fake.names == ["alpha", "beta"], "sorted, one run per repository"
    assert all(call.runtime == LOCAL_RUNTIME for call in fake.calls)
    assert all(call.npm_cache == tmp_path / ".npm" for call in fake.calls)
    assert all(call.timeout_s == 90 for call in fake.calls)


def test_run_node_gate_copies_without_git_and_node_modules_and_leaves_the_clone_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    fake = _install(monkeypatch, dict(TWO_REPOS))
    assert (repos["alpha"] / "node_modules" / "left").is_dir(), "the arm left one behind"

    _run(tmp_path, repos, pins)

    gate_dir = tmp_path / "gate-a-1"
    by_name = {call.repo_dir.name: call for call in fake.calls}
    assert by_name["alpha"].repo_dir == gate_dir / "alpha"
    assert by_name["beta"].repo_dir == gate_dir / "beta"
    assert not by_name["alpha"].had_git and not by_name["beta"].had_git
    assert not by_name["alpha"].had_node_modules and not by_name["beta"].had_node_modules
    assert (gate_dir / "alpha" / "package.json").read_text(encoding="utf-8") == (
        repos["alpha"] / "package.json"
    ).read_text(encoding="utf-8")
    assert (gate_dir / "alpha" / "src" / "index.js").is_file()
    assert not (gate_dir / "alpha" / ".git").exists()
    # The run's own install landed in the copy, never in the arm's clone.
    assert (gate_dir / "beta" / "node_modules").is_dir()
    assert not (repos["beta"] / "node_modules").exists()
    assert not (repos["beta"] / "test").exists()
    assert sorted(p.name for p in (repos["alpha"] / "node_modules").iterdir()) == ["left"]
    assert (repos["alpha"] / ".git" / "HEAD").is_file()


def test_run_node_gate_records_a_repo_without_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    repos["gamma"] = _arm_clone(tmp_path / "wt-a-1", "gamma", scripts={"lint": "eslint ."})
    pins["gamma"] = Member("gamma", "https://example.invalid/gamma", "main", "b" * 40, "code")
    fake = _install(monkeypatch, dict(TWO_REPOS))
    asked: list[str] = []

    def baseline_for(name: str) -> dict[str, str]:
        asked.append(name)
        return _baseline_for(name)

    g = _run(tmp_path, repos, pins, baseline_for)

    assert g.by_service["gamma"] == {
        "built": BUILT_NO_TESTS,
        "compiled": True,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": "none",
        "elapsed_s": 0.0,
        "install": "none",
    }
    assert BUILT_NO_TESTS == "no-tests"
    assert fake.names == ["alpha", "beta"], "nothing to run for gamma"
    assert asked == ["alpha", "beta"], "nothing to judge, so no baseline is computed for gamma"
    assert g.compiled is True, "a repository without tests does not hold the gate unclean"
    assert g.summary == (
        "3 repositories; 5 tests; 1 failing; 1 regressions"
        "; verified 2 of 3 changed repositories"  # gamma has no tests
    )


def test_run_node_gate_baseline_unusable_leaves_compiled_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    _install(monkeypatch, dict(TWO_REPOS))

    def baseline_for(name: str) -> dict[str, str]:
        if name == "alpha":
            raise BaselineUnusable("the baseline of alpha at aaaaaaaaaaaa timed out after 90s")
        return _baseline_for(name)

    g = _run(tmp_path, repos, pins, baseline_for)

    alpha = g.by_service["alpha"]
    assert alpha["baseline_error"] == "the baseline of alpha at aaaaaaaaaaaa timed out after 90s"
    assert alpha["compiled"] is False
    assert alpha["built"] == maven.BUILT_SUCCESS, "the run itself was fine"
    assert alpha["regressions"] == [] and alpha["newly_passing"] == []
    assert (alpha["tests"], alpha["failures"]) == (3, 1), "the outcomes are still recorded"
    assert "baseline_error" not in g.by_service["beta"]
    assert g.ran is True
    assert g.compiled is False, "a gate that could not judge never reads as clean"
    assert g.no_regressions is False
    assert g.regressions == []
    assert g.newly_passing == [BETA_202]
    assert g.baseline_failures == 1, "only the baselines that could be read are summed"
    assert g.summary == "2 repositories; 5 tests; 1 failing; 0 regressions"


def test_run_node_gate_repo_without_a_pin_is_a_baseline_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    del pins["alpha"]
    asked: list[str] = []

    def baseline_for(name: str) -> dict[str, str]:
        asked.append(name)
        return _baseline_for(name)

    _install(monkeypatch, dict(TWO_REPOS))

    g = _run(tmp_path, repos, pins, baseline_for)

    assert asked == ["beta"], "no pin, so the harness's baseline_for is never asked"
    assert "alpha" in g.by_service["alpha"]["baseline_error"]
    assert "pin" in g.by_service["alpha"]["baseline_error"]
    assert g.by_service["alpha"]["compiled"] is False
    assert g.compiled is False


def test_run_node_gate_built_values_for_timeout_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    _install(
        monkeypatch,
        {
            "alpha": Canned(
                stdout="TAP version 13\n# pause bank\nok 1 should be equal\n",
                exit_code=None,
                timed_out=True,
                elapsed_s=90.2,
            ),
            "beta": Canned(stdout="FAIL src/quotes.test.js\n", exit_code=1, junit=BETA_JUNIT),
        },
    )

    g = _run(tmp_path, repos, pins)

    alpha, beta = g.by_service["alpha"], g.by_service["beta"]
    assert alpha["built"] == BUILT_TIMEOUT == "timeout"
    assert alpha["compiled"] is False
    assert alpha["elapsed_s"] == 90.2
    assert alpha["source"] == "tap", "the partial stdout is still read"
    assert alpha["tests"] == 1
    assert beta["built"] == maven.BUILT_FAILURE
    assert beta["compiled"] is True, "exit 1 with outcomes is a red test run, not a broken build"
    assert beta["source"] == "junit"
    assert g.ran is True
    assert g.compiled is False
    # beta exits 1 with both of its cases passing, and the summary says so.
    assert beta["exit_nonzero"] is True and beta["baseline_exit_nonzero"] is None
    assert g.summary == "2 repositories; 3 tests; 0 failing; 0 regressions; 1 exit non-zero"


def test_run_node_gate_without_runtime_or_repos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    fake = _install(monkeypatch, dict(TWO_REPOS))

    skipped = _run(tmp_path, repos, pins, runtime=None)

    assert skipped.summary == "no container runtime - validation gate skipped"
    assert skipped.ran is False and skipped.compiled is False
    assert skipped.by_service == {}
    assert skipped.no_regressions is False

    empty = _run(tmp_path, {}, {})

    assert empty.summary == "no repository to test - nothing to run"
    assert empty.ran is False and empty.compiled is False
    assert empty.by_service == {}
    assert fake.calls == []
    assert not (tmp_path / "gate-a-1").exists(), "nothing was copied"


def test_run_node_gate_copy_failure_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos, pins = _polyrepo(tmp_path)
    fake = _install(monkeypatch, dict(TWO_REPOS))
    real_copy = node_gate._copy_tree

    def copy_tree(src: Path, dst: Path, *, skip: Any) -> int:
        if src.name == "alpha":
            raise OSError(524, "Unknown error 524")
        return real_copy(src, dst, skip=skip)

    monkeypatch.setattr(node_gate, "_copy_tree", copy_tree)

    g = _run(tmp_path, repos, pins)

    assert g.findings == ["alpha: gate copy failed: [Errno 524] Unknown error 524"]
    assert g.by_service["alpha"] == {
        "built": maven.BUILT_FAILURE,
        "compiled": False,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": "none",
        "elapsed_s": 0.0,
        "install": "none",
    }
    assert fake.names == ["beta"], "beta still runs"
    assert g.by_service["beta"]["built"] == maven.BUILT_SUCCESS
    assert g.ran is True
    assert g.compiled is False
    assert g.newly_passing == [BETA_202]
    assert g.summary == (
        "2 repositories; 2 tests; 0 failing; 0 regressions"
        "; verified 1 of 2 changed repositories"  # the copy that failed
    )


def test_copy_tree_skips_names_at_every_depth_and_counts_files(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "packages" / "lib" / "node_modules" / "dep").mkdir(parents=True)
    (src / "packages" / "lib" / "node_modules" / "dep" / "index.js").write_text(
        "", encoding="utf-8"
    )
    (src / "packages" / "lib" / "index.js").write_text("lib\n", encoding="utf-8")
    (src / ".git").mkdir()
    (src / ".git" / "HEAD").write_text("ref\n", encoding="utf-8")
    (src / "package.json").write_text("{}", encoding="utf-8")
    (src / "link").symlink_to(src / "package.json")

    copied = node_gate._copy_tree(src, tmp_path / "dst", skip={".git", "node_modules"})

    assert copied == 2
    assert sorted(str(p.relative_to(tmp_path / "dst")) for p in (tmp_path / "dst").rglob("*")) == [
        "package.json",
        "packages",
        "packages/lib",
        "packages/lib/index.js",
    ]
    assert not (tmp_path / "dst" / "link").exists(), "symlinks are not followed or copied"


def test_as_dict_shape_is_the_maven_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repos, pins = _polyrepo(tmp_path)
    _install(monkeypatch, dict(TWO_REPOS))

    g = _run(tmp_path, repos, pins)
    d = g.as_dict()

    # The many-part gate adds its four `suites_failed_to_run*` keys.
    own = {
        "suites_failed_to_run",
        "suites_failed_to_run_rows",
        "suites_failed_to_run_arm",
        "suites_failed_to_run_baseline",
        "coverage",  # ... and, from two repositories on, its coverage.
    }
    assert set(d) == set(GateResult().as_dict()) | own
    assert d["suites_failed_to_run"] == 0 and d["suites_failed_to_run_rows"] == []
    assert d["stale_modules"] == [] and g.stale_modules == []
    assert d["stale_reports_ignored"] == 0
    assert d["moved_aside"] is None and g.moved_aside is None
    assert d["findings"] == []
    assert d["by_service"] == g.by_service
    assert d["regressions"] == [ALPHA_TRUTHY]
    assert d["newly_passing"] == [BETA_202]
    assert d["no_regressions"] is False
    json.dumps(d)


def test_run_node_gate_reports_progress_per_repository_and_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a `progress`
    callable the gate reports `(repository, "start", {})` before a repository runs and
    `(repository, "end", {built, tests, elapsed_s, source})` after it, in repository order; a
    baseline computation reports `baseline_start`/`baseline_end` (`tests`, `elapsed_s`) around its
    run, nothing when the cache answers, and `baseline_end` with `error` when it is unusable.
    `progress=None` reports nothing (every other test of this module)."""
    repos, pins = _polyrepo(tmp_path)
    _install(monkeypatch, dict(TWO_REPOS))
    events: list[tuple[str, str, dict[str, Any]]] = []

    def record(repo: str, phase: str, fields: Mapping[str, Any]) -> None:
        events.append((repo, phase, dict(fields)))

    g = _run(tmp_path, repos, pins, progress=record)

    assert g.ran is True
    assert events == [
        ("alpha", "start", {}),
        ("alpha", "end", {"built": "success", "tests": 3, "elapsed_s": 1.5, "source": "tap"}),
        ("beta", "start", {}),
        ("beta", "end", {"built": "success", "tests": 2, "elapsed_s": 2.25, "source": "junit"}),
    ]

    # The baseline side: a run reports its start and end, the cache answers silently, an unusable
    # baseline ends with `error`.
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    _install(monkeypatch, {"alpha": Canned(stdout=TAPE, exit_code=1, elapsed_s=4.0)})
    events.clear()
    baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60, progress=record
    )
    assert [(r, p) for r, p, _ in events] == [
        ("alpha", "baseline_start"),
        ("alpha", "baseline_end"),
    ]
    assert events[0][2] == {}
    assert events[1][2]["tests"] == 3 and events[1][2]["elapsed_s"] >= 0.0
    events.clear()
    baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60, progress=record
    )
    assert events == [], "a cached baseline reports nothing"

    gamma = _corpus_repo(corpus_root, "gamma")
    _install(monkeypatch, {"gamma": Canned(exit_code=1, installed=False, make_node_modules=False)})
    events.clear()
    with pytest.raises(BaselineUnusable):
        baseline_outcomes_node(
            corpus_root, gamma, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60, progress=record
        )
    assert [(r, p) for r, p, _ in events] == [
        ("gamma", "baseline_start"),
        ("gamma", "baseline_end"),
    ]
    assert "failed" in events[1][2]["error"] and "elapsed_s" in events[1][2]


def test_baseline_clone_under_work_dir_results_under_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`work_dir=` places the `node-baseline-wt-*` clone (the install and the
    test run) there and removes it there, while the result file is written under `cache_dir`;
    without it the clone sits under `cache_dir`."""
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    work_dir = tmp_path / "local-scratch"
    work_dir.mkdir()
    fake = _install(monkeypatch, {"alpha": Canned(stdout=TAPE, exit_code=1)})

    result = baseline_outcomes_node(
        corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60, work_dir=work_dir
    )

    clone = work_dir / f"node-baseline-wt-alpha-{pin.pinned_sha[:12]}"
    assert fake.calls[0].repo_dir == clone.resolve()
    assert not clone.exists(), "removed where it was made"
    assert not (cache_dir / clone.name).exists(), "nothing cloned under the cache directory"
    assert baseline_cache_path(cache_dir, pin).is_file(), "the result file is under cache_dir"
    assert result == {ALPHA_EQUAL: "pass", ALPHA_TRUTHY: "fail", ALPHA_INNER: "pass"}

    beta = _corpus_repo(corpus_root, "beta")
    _install(monkeypatch, {"beta": Canned(stdout=TAPE, exit_code=0)})
    baseline_outcomes_node(corpus_root, beta, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60)
    assert fake.names == ["alpha"], "a fresh runner was installed for beta"


def test_baseline_install_failure_message_keeps_the_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cause of an install failure is in the first lines (npm 11 prints
    `code EUSAGE` and the reason, then forty lines of usage text) - the message keeps the head and
    the tail, and the sidecar records nothing (an unusable baseline writes no file)."""
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    usage = "\n".join(f"npm error   --allow-{i}" for i in range(60))
    _install(
        monkeypatch,
        {
            "alpha": Canned(
                stdout=f"npm error code EUSAGE\nnpm error Missing: fsevents@2.3.3 from lock file\n{usage}\n",
                exit_code=1,
                installed=False,
                make_node_modules=False,
            )
        },
    )

    with pytest.raises(BaselineUnusable) as excinfo:
        baseline_outcomes_node(corpus_root, pin, cache_dir, LOCAL_RUNTIME, tmp_path / ".npm", 60)

    message = str(excinfo.value)
    assert "code EUSAGE" in message and "fsevents@2.3.3" in message, "the head is kept"
    assert "--allow-59" in message, "the tail is kept"
    assert "lines elided" in message
    assert list(cache_dir.glob("node-baseline-*")) == []


def test_baseline_records_its_install_path_beside_the_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A computed baseline writes `node-baseline-<repo>-<sha12>-v4.install.json` with
    the install path its run took, and reports it in `baseline_end`; the outcomes file keeps its
    flat shape."""
    corpus_root = tmp_path / "corpus"
    pin = _corpus_repo(corpus_root, "alpha")
    cache_dir = tmp_path / "_baselines"
    _install(
        monkeypatch, {"alpha": Canned(stdout=TAPE, exit_code=0, install_how="ci\u2192install")}
    )
    events: list[tuple[str, str, dict[str, Any]]] = []

    result = baseline_outcomes_node(
        corpus_root,
        pin,
        cache_dir,
        LOCAL_RUNTIME,
        tmp_path / ".npm",
        60,
        progress=lambda repo, phase, fields: events.append((repo, phase, dict(fields))),
    )

    cache = baseline_cache_path(cache_dir, pin)
    assert json.loads(cache.read_text(encoding="utf-8")) == result
    sidecar = node_gate.baseline_install_path(cache_dir, pin)
    assert sidecar == cache.with_name(cache.name[: -len(".json")] + ".install")
    assert list(cache_dir.glob("node-baseline-*.json")) == [cache], "the sidecar is not a .json"
    # The sidecar also keeps the source the baseline was read from.
    assert json.loads(sidecar.read_text(encoding="utf-8")) == {
        "install": "ci\u2192install",
        "source": "tap",
        # and the exit status of the baseline's run.
        "exit_code": 0,
        # and the reader generation that read it.
        "reader": node_gate.BASELINE_READER,
    }
    assert events[-1][1] == "baseline_end" and events[-1][2]["install"] == "ci\u2192install"


def test_run_node_gate_records_the_install_path_and_a_failed_installs_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every `by_service` entry carries `install`; a repository whose install failed
    carries `install_error` with the head and tail of the run's output."""
    repos, pins = _polyrepo(tmp_path)
    canned = dict(TWO_REPOS)
    canned["alpha"] = Canned(
        stdout="corepack: EACCES: permission denied, symlink '/usr/local/bin/pnpm'\n" + "x\n" * 100,
        exit_code=1,
        installed=False,
        make_node_modules=False,
        install_how="yarn",
    )
    _install(monkeypatch, canned)

    g = _run(tmp_path, repos, pins)

    alpha, beta = g.by_service["alpha"], g.by_service["beta"]
    assert alpha["install"] == "yarn" and beta["install"] == "ci"
    assert "EACCES" in alpha["install_error"] and "lines elided" in alpha["install_error"]
    assert "install_error" not in beta
    assert alpha["compiled"] is False
