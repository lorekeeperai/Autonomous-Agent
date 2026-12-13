"""The polyrepo layout.

`multirepo.build_polyrepo_layout(corpus_root, members, dest)` serves every `Member` of a polyrepo
corpus as `dest/bare/<name>.git` - a bare mirror of the harness's shallow clone with
`refs/heads/<branch>` at the pin and `HEAD` pointing at it, so `git clone git://…/<name>.git` lands
on the repository's own branch name at its sha - guarded by a digest `pin.json`
(`{"kind": "polyrepo", "count": n, "digest": sha256 over the sorted "<name>:<sha>" lines}`): a
matching marker keeps the per-repository skip, a missing or different one tears `bare` down and
says so on stderr, the order `build_layout` keeps. Both entry points dispatch on `corpus.kind`,
pass `needle=corpus.needle` to `isolation_report`, refuse `--layout mono` for a
polyrepo corpus with one stderr line and exit 2 before the corpus is fetched, and default such a
corpus to `multirepo` (`abx_harness.default_layout`).

The fixture is three tiny repositories (`alpha`/`beta`/`gamma` on `main`/`master`/`develop`, two
commits each, a `package.json` naming `@mojaloop/<name>` - the needle in every repository) served
over `file://` and materialised by the real `ensure_corpus` into a tmp `AA_CORPUS_CACHE`, exactly
the shallow detached clones a run starts from. Nothing here reaches the network: every driver of
`abx_benchmark.main` calls `stub_pre_spend_probes`, `ensure_corpus` is re-faked to raise wherever
the step under test must come before it, and the registry entry is monkeypatched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from autonomous_agent.harness import abx_harness, multirepo
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.corpus import (
    CORPUS_CACHE_ENV,
    PINS_FILENAME,
    Member,
    ensure_corpus,
)
from autonomous_agent.harness.multirepo import (
    RepoDaemon,
    build_polyrepo_layout,
    isolation_report,
    prepare_workspace,
)
from tests.harness import polyrepo_support
from tests.harness.launch_support import SAMPLE_CORPUS
from tests.harness.polyrepo_support import (
    CORPUS_NAME,
    NEEDLE,
    TASK_ID,
    Polyrepo,
    _benchmark_argv,
    _git,
    _prepare_benchmark,
    _stop,
    _task,
)

#: The fixture, collected under this module too.
polyrepo = polyrepo_support.polyrepo

MONO_REFUSAL = (
    f"--layout mono is not available for the polyrepo corpus '{CORPUS_NAME}': there is no "
    "monorepo to serve; omit --layout or pass --layout multirepo"
)


def _ls_remote(repo: Path) -> dict[str, str]:
    """`git ls-remote <repo>` as `{ref: sha}` - what a client sees, `HEAD` included."""
    listing: dict[str, str] = {}
    for line in _git("ls-remote", str(repo), cwd=repo.parent).splitlines():
        sha, _, ref = line.partition("\t")
        listing[ref] = sha
    return listing


def _digest(members: tuple[Member, ...]) -> str:
    """The marker's digest, recomputed here from its definition: sha256 over the sorted
    `<name>:<sha>` lines joined by newlines."""
    lines = sorted(f"{p.name}:{p.pinned_sha}" for p in members)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def test_the_fixture_is_what_ensure_corpus_leaves(polyrepo: Polyrepo) -> None:
    for pin in polyrepo.corpus.members:
        clone = polyrepo.root / pin.name
        assert _git("rev-parse", "HEAD", cwd=clone).strip() == pin.pinned_sha
        assert (clone / ".git" / "shallow").is_file(), "a depth-1 fetch leaves a shallow clone"
        assert _git("branch", "--show-current", cwd=clone).strip() == "", "detached, no branch"
        assert NEEDLE in (clone / "package.json").read_text(encoding="utf-8")
    assert json.loads((polyrepo.root / PINS_FILENAME).read_text(encoding="utf-8")) == {
        p.name: p.pinned_sha for p in polyrepo.corpus.members
    }
    assert sorted(polyrepo.first) == ["alpha", "beta", "gamma"]


# --- build_polyrepo_layout ----------------------------------------------------------------------------


def test_build_polyrepo_layout_serves_every_repo_on_its_branch_at_the_pin(
    polyrepo: Polyrepo,
) -> None:
    bare, services = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)

    assert bare == polyrepo.dest / multirepo.BARE_DIRNAME
    assert services == ["alpha", "beta", "gamma"]
    for pin in polyrepo.corpus.members:
        served = bare / f"{pin.name}.git"
        listing = _ls_remote(served)
        assert listing == {
            "HEAD": pin.pinned_sha,
            f"refs/heads/{pin.branch}": pin.pinned_sha,
        }, pin.name
        assert (
            _git("symbolic-ref", "HEAD", cwd=served).strip() == f"refs/heads/{pin.branch}"
        ), f"{pin.name}: HEAD must point at the repository's own branch"
    assert (polyrepo.dest / "repos.txt").read_text(encoding="utf-8") == "alpha\nbeta\ngamma\n"
    assert json.loads((polyrepo.dest / "pin.json").read_text(encoding="utf-8")) == {
        "kind": "polyrepo",
        "count": 3,
        "digest": _digest(polyrepo.corpus.members),
    }


def test_the_digest_is_sha256_over_sorted_name_sha_lines(polyrepo: Polyrepo) -> None:
    members = polyrepo.corpus.members
    build_polyrepo_layout(polyrepo.root, members, polyrepo.dest)
    recorded = json.loads((polyrepo.dest / "pin.json").read_text(encoding="utf-8"))["digest"]

    lines = sorted(f"{p.name}:{p.pinned_sha}" for p in members)
    assert recorded == hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    assert len(recorded) == 64
    # Order-free: the same pins in another order are the same estate.
    reversed_dest = polyrepo.root.parent / "reversed"
    build_polyrepo_layout(polyrepo.root, tuple(reversed(members)), reversed_dest)
    assert (
        json.loads((reversed_dest / "pin.json").read_text(encoding="utf-8"))["digest"] == recorded
    )


def test_a_matching_marker_keeps_the_bare_repos(
    polyrepo: Polyrepo, capsys: pytest.CaptureFixture[str]
) -> None:
    bare, services = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)
    inodes = {s: (bare / f"{s}.git").stat().st_ino for s in services}
    capsys.readouterr()

    again, services_again = build_polyrepo_layout(
        polyrepo.root, polyrepo.corpus.members, polyrepo.dest
    )

    assert (again, services_again) == (bare, services)
    assert {s: (bare / f"{s}.git").stat().st_ino for s in services} == inodes, "re-mirrored"
    assert capsys.readouterr().err == "", "a matching marker announces nothing"


def test_a_changed_pin_tears_bare_down_and_says_so(
    polyrepo: Polyrepo, capsys: pytest.CaptureFixture[str]
) -> None:
    """One pin moves from a repository's first commit to its second: the corpus is re-fetched
    (as both entry points do before the layout), the marker differs, `bare` is rebuilt wholesale
    and the new sha is served."""
    alpha = polyrepo.corpus.members[0]
    assert alpha.name == "alpha"
    older = dataclasses.replace(
        polyrepo.corpus,
        members=(
            dataclasses.replace(alpha, pinned_sha=polyrepo.first["alpha"]),
            *polyrepo.corpus.members[1:],
        ),
    )
    ensure_corpus(older, polyrepo.env)
    bare, _ = build_polyrepo_layout(polyrepo.root, older.members, polyrepo.dest)
    assert _ls_remote(bare / "alpha.git")["refs/heads/main"] == polyrepo.first["alpha"]
    beta_inode = (bare / "beta.git").stat().st_ino
    old_digest, new_digest = _digest(older.members), _digest(polyrepo.corpus.members)
    assert old_digest != new_digest

    ensure_corpus(polyrepo.corpus, polyrepo.env)
    capsys.readouterr()
    bare2, services = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)

    assert (bare2, services) == (bare, ["alpha", "beta", "gamma"])
    err = capsys.readouterr().err
    assert (
        f"multirepo: {polyrepo.dest} holds 3 repos built at digest {old_digest[:12]}; forcing a "
        f"rebuild at digest {new_digest[:12]}"
    ) in err
    assert (
        _ls_remote(bare / "alpha.git")["refs/heads/main"] == alpha.pinned_sha
    ), "the new pin is served"
    assert (bare / "beta.git").stat().st_ino != beta_inode, "bare is torn down whole, not per repo"
    assert json.loads((polyrepo.dest / "pin.json").read_text(encoding="utf-8"))["digest"] == (
        new_digest
    )


def test_a_missing_marker_rebuilds(polyrepo: Polyrepo, capsys: pytest.CaptureFixture[str]) -> None:
    bare, _ = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)
    before = (bare / "gamma.git").stat().st_ino
    (polyrepo.dest / "pin.json").unlink()
    capsys.readouterr()

    build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)

    err = capsys.readouterr().err
    assert "holds 3 repos built at an unrecorded pin; forcing a rebuild at digest" in err
    assert (bare / "gamma.git").stat().st_ino != before, "a layout with no marker is rebuilt"
    assert json.loads((polyrepo.dest / "pin.json").read_text(encoding="utf-8")) == {
        "kind": "polyrepo",
        "count": 3,
        "digest": _digest(polyrepo.corpus.members),
    }


def test_a_clone_from_the_daemon_lands_on_the_branch_at_the_pin(
    polyrepo: Polyrepo, tmp_path: Path
) -> None:
    bare, _ = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)
    gamma = polyrepo.corpus.members[2]
    assert (gamma.name, gamma.branch) == ("gamma", "develop")

    with RepoDaemon(bare) as daemon:
        into = daemon.clone("gamma", tmp_path / "trial" / "gamma")

    assert _git("branch", "--show-current", cwd=into).strip() == "develop"
    assert _git("rev-parse", "HEAD", cwd=into).strip() == gamma.pinned_sha
    assert json.loads((into / "package.json").read_text(encoding="utf-8"))["name"] == (
        "@mojaloop/gamma"
    )


def test_isolation_report_reaches_one_of_three_served(polyrepo: Polyrepo, tmp_path: Path) -> None:
    bare, services = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)

    with RepoDaemon(bare) as daemon:
        cwd, _scratch = prepare_workspace(daemon, "alpha", tmp_path / "probe")
        report = isolation_report(cwd, bare, services, needle=NEEDLE)

    assert report["needle"] == NEEDLE
    assert report["services_reached"] == ["alpha"]
    assert report["reaches_only_starting_repo"] is True
    assert report["bare_repos_served"] == 3
    assert report["all_services_served"] is True


# --- the entry points ---------------------------------------------------------------------------------


def test_abx_benchmark_dry_run_dispatches_on_corpus_kind(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    monkeypatch.setattr(multirepo, "build_layout", _stop)  # the mono builder must not be reached

    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run"))

    assert code == 4
    err = capsys.readouterr().err
    assert "layout: 3 services on port" in err
    assert "['alpha'] reachable from the start repo" in err
    isolation = json.loads((tmp_path / "runs" / "t" / "isolation.json").read_text(encoding="utf-8"))
    assert isolation["needle"] == NEEDLE
    assert isolation["services_reached"] == ["alpha"]
    assert isolation["bare_repos_served"] == 3
    served = polyrepo.dest / multirepo.BARE_DIRNAME
    assert sorted(p.name for p in served.glob("*.git")) == ["alpha.git", "beta.git", "gamma.git"]
    assert json.loads((polyrepo.dest / "pin.json").read_text(encoding="utf-8"))["kind"] == (
        "polyrepo"
    )
    meta = json.loads(
        (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["layout"] == "multirepo", "a polyrepo corpus defaults to multirepo"


def test_abx_benchmark_refuses_layout_mono_for_a_polyrepo_corpus(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refused before the corpus is fetched (an empty cache, `ensure_corpus` a stop) and before
    any probe (`canary_preflight` a stop): exit 2 and one line, no run directory."""
    empty_cache = tmp_path / "empty-cache"
    _prepare_benchmark(tmp_path, monkeypatch, cache=empty_cache, corpus=polyrepo.corpus)
    monkeypatch.setattr(abx_benchmark, "canary_preflight", _stop)

    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--layout", "mono"))

    assert code == abx_benchmark.EXIT_PREFLIGHT == 2
    err = capsys.readouterr().err
    assert MONO_REFUSAL in err
    assert err.count("--layout mono is not available") == 1
    assert "fetching" not in err, "the refusal comes before the corpus fetch"
    assert not (tmp_path / "runs").exists(), "a refused run writes no run directory"
    assert not empty_cache.exists()


def test_abx_harness_refuses_layout_mono_for_a_polyrepo_corpus(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_cache = tmp_path / "empty-cache"
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(empty_cache))
    monkeypatch.setattr(abx_harness, "get_task", lambda task_id: _task())
    monkeypatch.setattr(abx_harness, "get_corpus", lambda name=None: polyrepo.corpus)
    monkeypatch.setattr(abx_harness, "ensure_corpus", _stop)
    monkeypatch.setattr(abx_harness, "missing_scorer", _stop)

    code = abx_harness.main(
        [
            "--task",
            TASK_ID,
            "--corpus",
            CORPUS_NAME,
            "--arm",
            "b",
            "--skip-maven",
            "--layout",
            "mono",
        ]
    )

    assert code == 2
    err = capsys.readouterr().err
    assert MONO_REFUSAL in err
    assert "fetching" not in err
    assert not empty_cache.exists()


def test_abx_harness_layout_default_follows_the_corpus_kind(polyrepo: Polyrepo) -> None:
    """The harness parser's `--layout` default is `None` and `main` resolves it through
    `default_layout(corpus)` - `mono` for a single-repository corpus, `multirepo` for a
    polyrepo one - so a polyrepo run needs no `--layout`."""
    assert abx_harness.default_layout(SAMPLE_CORPUS) == "mono"
    assert abx_harness.default_layout(polyrepo.corpus) == "multirepo"
    assert "corpus.kind" in inspect.getsource(abx_harness.default_layout)

    source = inspect.getsource(abx_harness.main)
    start = source.index('"--layout"')
    block = source[start : source.index("ap.add_argument(", start)]
    assert "default=None" in block, "the harness's --layout default was 'mono'"
    assert "layout = args.layout or default_layout(corpus)" in source
    assert "args.layout ==" not in source, "every later test reads the resolved layout"


def test_polyrepo_layout_refusal_is_a_pure_function(polyrepo: Polyrepo) -> None:
    assert abx_harness.polyrepo_layout_refusal("mono", polyrepo.corpus) == MONO_REFUSAL
    assert abx_harness.polyrepo_layout_refusal("multirepo", polyrepo.corpus) is None
    assert abx_harness.polyrepo_layout_refusal("mono", SAMPLE_CORPUS) is None
    assert abx_harness.polyrepo_layout_refusal("multirepo", SAMPLE_CORPUS) is None


def test_both_entry_points_pass_the_corpus_needle() -> None:
    for entry in (abx_benchmark._run_task, abx_harness.main):
        source = inspect.getsource(entry)
        assert "needle=corpus.needle" in source, entry.__qualname__
        assert "needle=ALLOCATION_KEY" not in source, entry.__qualname__
        assert "build_polyrepo_layout(" in source, entry.__qualname__
        assert 'corpus.kind == "polyrepo"' in source, entry.__qualname__


def test_fixture_task_and_corpus_are_hermetic() -> None:
    task = _task()
    assert task.corpus == CORPUS_NAME and task.start_repo == "alpha"
    assert CORPUS_NAME not in corpus_module.REGISTRY
    assert TASK_ID not in abx_benchmark.TASKS


# --- the isolation probe of a polyrepo clone -----------------------------------------------------------


def _plant_lookalike(cwd: Path, sibling: str) -> None:
    """A subdirectory of the start clone named like a sibling repository, carrying the needle - what
    `central-ledger/documentation/` is to the `documentation` repository.
    """
    (cwd / sibling).mkdir()
    (cwd / sibling / "README.md").write_text(f"{NEEDLE} inside {sibling}\n", encoding="utf-8")


def test_a_subdirectory_named_like_a_sibling_is_not_a_reach_for_a_polyrepo_clone(
    polyrepo: Polyrepo, tmp_path: Path
) -> None:
    bare, services = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)
    with RepoDaemon(bare) as daemon:
        cwd, _scratch = prepare_workspace(daemon, "alpha", tmp_path / "probe")
        _plant_lookalike(cwd, "beta")
        poly = isolation_report(cwd, bare, services, needle=NEEDLE, polyrepo=True)
        mono = isolation_report(cwd, bare, services, needle=NEEDLE)

    assert poly["attribution"] == "cwd"
    assert poly["services_reached"] == ["alpha"]
    assert poly["services_outside_starting_repo"] == []
    assert poly["reaches_only_starting_repo"] is True
    assert poly["all_services_served"] is True
    # The monorepo rule is pinned, byte for byte in effect: the look-alike reads as a reach.
    assert mono["attribution"] == "leading_component"
    assert mono["services_reached"] == ["alpha", "beta"]
    assert mono["services_outside_starting_repo"] == ["beta"]
    assert mono["reaches_only_starting_repo"] is False
    assert {k for k in poly if k != "attribution"} == {k for k in mono if k != "attribution"}


def test_exit_criteria_polyrepo_isolation_probe(
    polyrepo: Polyrepo,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The polyrepo isolation probe attributes every hit to the start repository."""
    # (1) the look-alike directory is one service under polyrepo=True, two under the default
    bare, services = build_polyrepo_layout(polyrepo.root, polyrepo.corpus.members, polyrepo.dest)
    with RepoDaemon(bare) as daemon:
        cwd, _scratch = prepare_workspace(daemon, "alpha", tmp_path / "probe")
        _plant_lookalike(cwd, "gamma")
        assert isolation_report(cwd, bare, services, needle=NEEDLE, polyrepo=True)[
            "services_reached"
        ] == ["alpha"]
        assert isolation_report(cwd, bare, services, needle=NEEDLE)["services_reached"] == [
            "alpha",
            "gamma",
        ]
    # (2) the dry run's isolation.json carries the attribution and the verdict
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    monkeypatch.setattr(multirepo, "build_layout", _stop)
    assert abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run")) == 4
    capsys.readouterr()
    isolation = json.loads((tmp_path / "runs" / "t" / "isolation.json").read_text(encoding="utf-8"))
    assert isolation["attribution"] == "cwd"
    assert isolation["reaches_only_starting_repo"] is True
    assert isolation["all_services_served"] is True
    # (3) both entry points pass the corpus kind
    for entry in (abx_benchmark._run_task, abx_harness.main):
        assert 'polyrepo=corpus.kind == "polyrepo"' in inspect.getsource(entry), entry.__qualname__
