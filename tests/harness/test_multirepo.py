"""Tests for the multirepo module.

These build a tiny synthetic monorepo rather than fetching a real corpus, so they are
hermetic and fast. The important one is the isolation assertion: a gate that cannot fail
is decoration.

Only two tests in this file start a
``git daemon``, deliberately: it is absent on some machines, so anything that can be proven
over a filesystem path is - ``git clone /path`` writes the same
``refs/remotes/origin/HEAD`` a ``git://`` clone does, which is the whole of what
``repo_diff``'s baseline needs.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest

from autonomous_agent.harness import multirepo
from autonomous_agent.harness.multirepo import (
    PRUNED_DIRS,
    RepoDaemon,
    build_layout,
    cloned_repos,
    collect,
    environment_preamble,
    isolation_report,
    repo_diff,
    service_names,
)

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=_GIT_ENV)


def _git_out(*args: str, cwd: Path) -> str:
    """Same call, but the tests need to read what git said - e.g. a served repo's bytes."""
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


@pytest.fixture
def mono(tmp_path: Path) -> tuple[Path, str]:
    """A three-service monorepo, one of which contains the needle twice over."""
    root = tmp_path / "mono"
    for svc, body in [
        ("svc-alpha", "ALLOCATION_KEY = 1\n"),
        ("svc-beta", "print('beta')\n"),
        ("not-a-service", "ignored\n"),
    ]:
        d = root / svc
        d.mkdir(parents=True)
        (d / "main.py").write_text(body)
    (root / "svc-beta" / "extra.py").write_text("ALLOCATION_KEY = 2\n")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    return root, sha


def test_the_prefix_selects_services_and_nothing_else(mono: tuple[Path, str]) -> None:
    """The corpus-specific prefix is a parameter, not a hardcoded 'ts-'."""
    root, sha = mono
    assert service_names(root, sha, prefix="svc-") == ["svc-alpha", "svc-beta"]
    assert service_names(root, sha, prefix="not-") == ["not-a-service"]


def test_build_layout_is_idempotent_and_content_identical(mono: tuple[Path, str]) -> None:
    root, sha = mono
    bare, services = build_layout(root, sha, root.parent / "layout", prefix="svc-")
    assert services == ["svc-alpha", "svc-beta"]
    assert sorted(p.name for p in bare.glob("*.git")) == ["svc-alpha.git", "svc-beta.git"]
    assert (root.parent / "layout" / "repos.txt").read_text().split() == services
    # Second call must not rebuild or raise; byte-identity is asserted inside.
    again, services_again = build_layout(root, sha, root.parent / "layout", prefix="svc-")
    assert (again, services_again) == (bare, services)


def test_isolation_report_can_actually_fail(mono: tuple[Path, str]) -> None:
    """The isolation assertion must distinguish a split estate from a monorepo.

    grep prefixes every path with the search root, so a filter on paths not starting './'
    matches nothing and would read `reaches_only_starting_repo` True for a monorepo too.
    The split case and the monorepo case are both asserted, which is exactly the
    discrimination the gate exists to provide.
    """
    root, sha = mono
    bare, services = build_layout(root, sha, root.parent / "layout", prefix="svc-")

    # Split estate: searching one clone reaches only that clone.
    from autonomous_agent.harness.multirepo import RepoDaemon

    with RepoDaemon(bare) as daemon:
        clone = daemon.clone("svc-alpha", root.parent / "trial" / "svc-alpha")
        split = isolation_report(clone, bare, services, needle="ALLOCATION_KEY")
    assert split["reaches_only_starting_repo"] is True
    assert split["all_services_served"] is True
    assert split["services_outside_starting_repo"] == []

    # Monorepo: the same search from the root reaches a sibling service, so the
    # premise is false and the report must say so.
    monolithic = isolation_report(root, bare, services, needle="ALLOCATION_KEY")
    assert (
        monolithic["reaches_only_starting_repo"] is False
    ), "a monorepo grep reaches siblings; a gate that cannot see that is decoration"
    reached_outside = monolithic["services_outside_starting_repo"]
    assert isinstance(reached_outside, list) and "svc-beta" in reached_outside


def test_all_services_served_detects_an_incomplete_estate(mono: tuple[Path, str]) -> None:
    root, sha = mono
    bare, services = build_layout(root, sha, root.parent / "layout", prefix="svc-")
    report = isolation_report(root, bare, [*services, "svc-missing"], needle="nothing-here")
    assert report["all_services_served"] is False


def test_cloned_repos_and_collect_see_only_real_clones(mono: tuple[Path, str]) -> None:
    root, sha = mono
    bare, services = build_layout(root, sha, root.parent / "layout", prefix="svc-")
    from autonomous_agent.harness.multirepo import RepoDaemon

    with RepoDaemon(bare) as daemon:
        trial = root.parent / "trial2"
        cwd = daemon.clone("svc-alpha", trial / "svc-alpha")
        scratch = trial / "scratch"
        scratch.mkdir(parents=True)
        # A directory named after a service but not cloned must not count.
        (scratch / "svc-beta").mkdir()
        assert sorted(cloned_repos(cwd, scratch, services)) == ["svc-alpha"]

        daemon.clone("svc-beta", scratch / "real-beta" / "svc-beta")
        assert sorted(cloned_repos(cwd, scratch, services)) == ["svc-alpha", "svc-beta"]

        (cwd / "new.py").write_text("added\n")
        diff, touched = collect(cwd, scratch, services)
        assert touched == ["svc-alpha"], "only the repo that changed is reported"
        assert "svc-alpha/new.py" in diff, "paths are prefixed so scoring is layout-agnostic"


@pytest.fixture
def clone_at_a_pin(tmp_path: Path) -> Path:
    """A clone of a one-commit repo, standing in for ``RepoDaemon.clone``.

    ``git clone <path>`` sets up the same ``refs/remotes/origin/HEAD`` a ``git://``
    clone does, so the baseline ``repo_diff`` picks is exercised for real without
    needing ``git daemon`` - absent on some machines, where every test that starts
    one fails for a reason that has nothing to do with this module.
    """
    origin = tmp_path / "origin" / "svc-alpha"
    origin.mkdir(parents=True)
    for name in ("unstaged.py", "staged.py", "committed.py"):
        (origin / name).write_text("pinned\n")
    _git("init", "-q", "-b", "master", ".", cwd=origin)
    _git("add", "-A", ".", cwd=origin)
    _git("commit", "-q", "-m", "pin", cwd=origin)

    trial = tmp_path / "trial"
    trial.mkdir()
    work = trial / "svc-alpha"
    _git("clone", "-q", str(origin), str(work), cwd=trial)
    return work


def test_repo_diff_sees_committed_work_and_the_three_uncommitted_kinds(
    clone_at_a_pin: Path,
) -> None:
    """An arm that committed its change is scored like one that did not.

    All four ways an arm can leave a change in a clone have to reach the diff, because
    nothing tells it which one to use: an unstaged edit, a staged edit, an untracked new
    file, and a commit. The baseline is the commit the repo was cloned at, so the last one
    counts. A bare ``git diff`` would miss two of the four - the committed change and, less
    obviously, the *staged* one, because ``git diff`` with no argument compares the index
    to the working tree and a fully staged edit differs from neither.
    """
    repo = clone_at_a_pin

    (repo / "unstaged.py").write_text("pinned\nunstaged\n")

    (repo / "staged.py").write_text("pinned\nstaged\n")
    _git("add", "staged.py", cwd=repo)

    (repo / "untracked.py").write_text("brand new\n")

    (repo / "committed.py").write_text("pinned\ncommitted\n")
    _git("add", "committed.py", cwd=repo)
    _git("commit", "-q", "-m", "an arm that commits its work", cwd=repo)

    diff = repo_diff(repo)

    assert "+unstaged" in diff, "unstaged edits must be scored"
    assert "+staged" in diff, "staged edits must be scored"
    assert "+brand new" in diff, "untracked new files must be scored"
    assert "+committed" in diff, "committed work must be scored - this is defect 3"

    # The service-name prefixing is the contract `collect` depends on.
    for name in ("unstaged.py", "staged.py", "untracked.py", "committed.py"):
        assert f"+++ b/svc-alpha/{name}" in diff, f"{name} lost its service prefix"
    assert "+++ b/svc-alpha/svc-alpha/" not in diff, "the prefix must not be applied twice"


def test_repo_diff_leaves_the_developers_build_lock_out(tmp_path: Path) -> None:
    """`.aa-build.lock` at a repository's root is the run's build lock, created by the
    first `mvn` of the run; the arm's diff - and so its touched-service list and its scored change set -
    must not carry it."""
    from autonomous_agent.config import BUILD_LOCK_FILE
    from autonomous_agent.harness import multirepo

    assert multirepo.BUILD_LOCK_FILE == BUILD_LOCK_FILE, "the harness spells the product's literal"
    repo = tmp_path / "svc-alpha"
    repo.mkdir()
    _git("init", "-q", cwd=repo)
    (repo / "a.py").write_text("print(1)\n", encoding="utf-8")
    _git("add", "a.py", cwd=repo)
    _git("commit", "-q", "-m", "baseline", cwd=repo)
    (repo / "b.py").write_text("print(2)\n", encoding="utf-8")
    (repo / BUILD_LOCK_FILE).write_text("", encoding="utf-8")
    diff = repo_diff(repo)
    assert "+++ b/svc-alpha/b.py" in diff
    assert BUILD_LOCK_FILE not in diff
    (repo / "b.py").unlink()
    assert repo_diff(repo).strip() == "", "the lock alone is no change"


def test_repo_diff_without_a_remote_still_sees_uncommitted_work(tmp_path: Path) -> None:
    """The baseline falls back to ``HEAD`` when there is no remote-tracking ref.

    Every repo in a real trial is a clone, so this is the defensive path - but it must
    not raise, and it must still report the three uncommitted kinds of change - including
    the staged one, which a bare ``git diff`` would miss. It cannot
    report committed work, because a repo with no remote carries no record of the commit
    it started from; see ``_diff_baseline`` for why guessing one is worse.
    """
    repo = tmp_path / "svc-lonely"
    repo.mkdir()
    (repo / "a.py").write_text("one\n")
    _git("init", "-q", "-b", "master", ".", cwd=repo)
    _git("add", "-A", ".", cwd=repo)
    _git("commit", "-q", "-m", "init", cwd=repo)

    assert repo_diff(repo) == "", "an untouched repo has an empty diff"

    (repo / "a.py").write_text("one\ntwo\n")
    (repo / "new.py").write_text("new\n")
    _git("add", "new.py", cwd=repo)
    diff = repo_diff(repo)
    assert "+two" in diff and "+new" in diff
    assert "+++ b/svc-lonely/a.py" in diff


def test_repo_diff_of_a_repo_with_no_commits_scores_everything_in_it(tmp_path: Path) -> None:
    """An unborn ``HEAD`` must not swallow an arm's work.

    ``git diff HEAD`` in a repo with no commits is an error, not an empty diff, and
    ``repo_diff`` swallows git's failures by design (``check=False``) - so a baseline of
    ``HEAD`` alone would score a repo an arm created itself as untouched. The
    baseline falls through to the empty tree, against which every file is an addition.
    """
    repo = tmp_path / "svc-fresh"
    repo.mkdir()
    _git("init", "-q", "-b", "master", ".", cwd=repo)
    (repo / "written.py").write_text("the arm's whole contribution\n")

    diff = repo_diff(repo)
    assert "+++ b/svc-fresh/written.py" in diff
    assert "+the arm's whole contribution" in diff


def test_build_layout_rebuilds_when_the_corpus_is_re_pinned(
    mono: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    """An existing ``<svc>.git`` is accepted only when the pin that built it matches.

    The layout directory carries a pin marker, and a mismatch forces a rebuild: without it
    the second ``build_layout`` would return
    immediately with the served repo still holding sha1's bytes, so an A/B run at sha2 would
    measure an estate at sha1 and say nothing about it.
    """
    root, sha1 = mono
    dest = root.parent / "layout"
    bare, _ = build_layout(root, sha1, dest, prefix="svc-")
    served = bare / "svc-alpha.git"
    assert "AFTER-REPIN" not in _git_out("show", "HEAD:main.py", cwd=served)

    (root / "svc-alpha" / "main.py").write_text("ALLOCATION_KEY = 1\nAFTER-REPIN\n")
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "re-pin", cwd=root)
    sha2 = _git_out("rev-parse", "HEAD", cwd=root).strip()
    assert sha2 != sha1

    capsys.readouterr()
    bare2, services2 = build_layout(root, sha2, dest, prefix="svc-")
    assert (bare2, services2) == (bare, ["svc-alpha", "svc-beta"])
    assert "AFTER-REPIN" in _git_out(
        "show", "HEAD:main.py", cwd=served
    ), "the served repo must hold the bytes of the new pin"
    assert (
        "rebuild" in capsys.readouterr().err.lower()
    ), "a forced rebuild is a fact about the estate and must be said out loud"


def test_build_layout_records_its_pin_and_stays_quiet_when_it_matches(
    mono: tuple[Path, str], capsys: pytest.CaptureFixture[str]
) -> None:
    """The fast idempotent path survives the pin check: same inputs, no notice, no rebuild.

    All three fields are asserted, not just the sha, because ``prefix`` decides which
    directories became services and ``branch`` decides where a clone lands - a layout built
    with either of the others is as wrong for this caller as one built at another commit.
    The inode check is what distinguishes "did not rebuild" from "rebuilt identically":
    the served repo has to be the same directory, not an equivalent one.
    """
    root, sha = mono
    dest = root.parent / "layout"
    bare, _ = build_layout(root, sha, dest, prefix="svc-")
    assert json.loads((dest / "pin.json").read_text()) == {
        "sha": sha,
        "prefix": "svc-",
        "branch": "master",
    }
    before = (bare / "svc-alpha.git").stat().st_ino

    capsys.readouterr()
    build_layout(root, sha, dest, prefix="svc-")
    assert capsys.readouterr().err == "", "a matching pin must not announce a rebuild"
    assert (bare / "svc-alpha.git").stat().st_ino == before, "the fast path re-cloned anyway"


def test_isolation_report_key_names_what_it_holds(mono: tuple[Path, str]) -> None:
    """The key names services and holds service names.

    The service is the unit that discriminates a split
    estate from a monorepo. No key naming hit paths
    exists, or a reader would believe it holds paths.
    """
    root, sha = mono
    bare, services = build_layout(root, sha, root.parent / "layout", prefix="svc-")
    report = isolation_report(root, bare, services, needle="ALLOCATION_KEY")

    # Standing in the monorepo root, both services are "outside" it: the search reaches
    # two services and the repo it is standing in ("mono") is neither of them.
    assert report["services_outside_starting_repo"] == ["svc-alpha", "svc-beta"]
    assert "hits_outside_starting_repo" not in report
    assert report["reaches_only_starting_repo"] is False


def test_the_preamble_says_a_clone_may_be_changed(tmp_path: Path) -> None:
    """``collect`` scores a diff in any cloned repo; the arm must be told so.

    This is the text of the prompt both arms receive, so it is a comparability boundary as
    much as a feature.

    Constructed without entering ``RepoDaemon`` - the preamble reads only ``.port``, so no
    daemon has to run for this, which keeps the test hermetic on a machine that has no
    ``git daemon``.
    """
    daemon = RepoDaemon(tmp_path, port=19418)
    text = environment_preamble(
        "svc-alpha", daemon, ["svc-alpha", "svc-beta"], Path("/tmp/scratch")
    )

    assert "read or change them" in text, "the affordance collect scores must be described"
    assert "deliverable" in text, "an arm must be told where a cross-repo edit belongs"
    assert "19418" in text and "- svc-beta" in text, "the existing affordances must survive"


# --- the preamble a contained agent arm reads --------------------------------------------------------

_PREAMBLE_PIN = (
    "\n\n---\nWorking environment. You are in a checkout of the repository `central-ledger`, one of 2 "
    "repositories owned by this organisation. Each is a separate repository: searching your working "
    "directory reaches this repository only.\n\nThe other repositories are served read-only at "
    "`git://127.0.0.1:40000/<name>.git`. You can clone any of them under `/tmp/x/wt-a-1/scratch` to read "
    "or change them; you cannot search a repository's contents without cloning it first.\n\nMake changes "
    "to another repository inside your clone of it - that clone is the deliverable for that repository, "
    "exactly as a branch in it would be.\n\nThe organisation's repositories are:\n- central-ledger\n"
    "- quoting-service\n"
)


def test_contained_preamble_names_the_container_estate_and_scratch() -> None:
    """`contained_preamble` tells a contained agent arm to clone from `<estate>/<name>.git`
    under `<scratch>` - file protocol through a read-only bind, no daemon address, no host path - with
    the same sentences otherwise; `environment_preamble` (arm X's text) is unchanged byte for byte.
    """
    from autonomous_agent.harness.multirepo import contained_preamble

    class _Daemon:
        port = 40000

    services = ["central-ledger", "quoting-service"]
    daemon = cast(RepoDaemon, _Daemon())  # the function reads `.port` only
    assert (
        environment_preamble("central-ledger", daemon, services, Path("/tmp/x/wt-a-1/scratch"))
        == _PREAMBLE_PIN
    )
    text = contained_preamble(
        "central-ledger", services, estate="/home/agent/estate", scratch="/workspace/scratch"
    )
    assert text.startswith(
        "\n\n---\nWorking environment. You are in a checkout of the repository `central-ledger`"
    )
    assert "`git clone /home/agent/estate/<name>.git`" in text
    assert "`/workspace/scratch`" in text
    for forbidden in ("git://", "127.0.0.1", "/tmp/", "/home/ec2-user", "/mnt/"):
        assert forbidden not in text, forbidden
    assert "that clone is the deliverable for that repository" in text
    assert text.endswith(
        "The organisation's repositories are:\n- central-ledger\n- quoting-service\n"
    )
    real = contained_preamble(
        "central-ledger",
        services,
        estate="/mnt/aa/corpora/mojaloop-multirepo/bare",
        scratch="/mnt/aa/runs/r/wt-a-1/scratch",
    )
    assert "`git clone /mnt/aa/corpora/mojaloop-multirepo/bare/<name>.git`" in real
    assert "`/mnt/aa/runs/r/wt-a-1/scratch`" in real


# --- the estate without a daemon, for AgentCore ------------------------------------------------------


def _bare_estate(tmp_path: Path) -> Path:
    origin = tmp_path / "origin" / "central-ledger"
    origin.mkdir(parents=True)
    _git("init", "-q", "-b", "main", ".", cwd=origin)
    (origin / "package.json").write_text('{"name": "central-ledger"}\n', encoding="utf-8")
    _git("add", "-A", ".", cwd=origin)
    _git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "one", cwd=origin)
    bare = tmp_path / "bare"
    bare.mkdir()
    _git("clone", "-q", "--bare", str(origin), str(bare / "central-ledger.git"), cwd=tmp_path)
    return bare


def test_bare_remote_clones_with_the_file_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`BareRemote` has the daemon's interface and no process: `port` is `None`, `url` is the bare
    repository's path, entering it spawns nothing, and `prepare_workspace` clones through it."""
    from autonomous_agent.harness.multirepo import BareRemote, prepare_workspace

    bare = _bare_estate(tmp_path)
    spawned: list[list[str]] = []
    real_popen = subprocess.Popen

    def recording_popen(args: Any, *a: Any, **k: Any) -> Any:
        spawned.append([str(x) for x in args])
        return real_popen(args, *a, **k)

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    with BareRemote(bare) as remote:
        assert remote.port is None and remote.bare == bare
        assert remote.url("central-ledger") == str(bare / "central-ledger.git")
        cwd, scratch = prepare_workspace(remote, "central-ledger", tmp_path / "wt-a-1")
    assert spawned, "git clone ran"
    assert not [argv for argv in spawned if "daemon" in argv], "no git daemon process"
    assert (cwd / "package.json").read_text(encoding="utf-8") == '{"name": "central-ledger"}\n'
    assert scratch == tmp_path / "wt-a-1" / "scratch" and scratch.is_dir()


def test_estate_remote_is_chosen_by_the_backend(tmp_path: Path) -> None:
    """`estate_remote` serves the estate by the file protocol on AgentCore (every role and arm is
    another session, the orchestrator's loopback is out of their reach) and by `git daemon` otherwise;
    `estate_transport` names the choice for `run-meta.json`."""
    from autonomous_agent.harness.multirepo import BareRemote, estate_remote, estate_transport

    assert isinstance(estate_remote(tmp_path, backend="agentcore"), BareRemote)
    assert isinstance(estate_remote(tmp_path, backend="docker"), RepoDaemon)
    assert isinstance(estate_remote(tmp_path, backend=None), RepoDaemon)
    assert estate_transport("agentcore") == "file"
    assert estate_transport("docker") == "daemon" and estate_transport(None) == "daemon"


def _fake_repo(path: Path) -> Path:
    """A directory that `cloned_repos` recognises as a repository (a `.git` entry), with one file."""
    (path / ".git").mkdir(parents=True)
    (path / "index.js").write_text("module.exports = 1\n")
    return path


def test_cloned_repos_prunes_node_modules_and_stops_at_a_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finder walks with
    `os.walk`, prunes `node_modules` and `.git` in place and does not descend into a repository, so an
    installed clone is found by its name and its tens of thousands of dependency files are never
    listed (walking them over a network file system takes minutes); a clone nested under a plain
    subdirectory is still found, a decoy `.git` under `node_modules` or inside another repository is
    not."""
    services = ["svc-alpha", "svc-beta", "svc-gamma", "svc-delta"]
    cwd = _fake_repo(tmp_path / "trial" / "svc-alpha")
    scratch = tmp_path / "trial" / "scratch"
    beta = _fake_repo(scratch / "svc-beta")
    # An installed repository: a dependency tree with a decoy repository inside it.
    (beta / "node_modules" / "decoy" / "svc-gamma" / ".git").mkdir(parents=True)
    # A repository nested inside another repository is not descended into.
    (beta / "vendor" / "svc-delta" / ".git").mkdir(parents=True)
    # A decoy under a bare node_modules at the scratch root is never entered either.
    (scratch / "node_modules" / "svc-gamma" / ".git").mkdir(parents=True)
    # A clone nested under a plain subdirectory is still found.
    gamma = _fake_repo(scratch / "deeper" / "svc-gamma")
    # A directory named after a service without `.git` does not count.
    (scratch / "svc-delta").mkdir()

    listed: list[str] = []
    real_walk = multirepo.os.walk

    def recording_walk(top: Any, *args: Any, **kwargs: Any) -> Any:
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            listed.append(str(dirpath))
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(multirepo.os, "walk", recording_walk)

    found = cloned_repos(cwd, scratch, services)

    assert found == {"svc-alpha": cwd, "svc-beta": beta, "svc-gamma": gamma}
    assert PRUNED_DIRS == frozenset({"node_modules", ".git"})
    assert not any("node_modules" in d for d in listed), listed
    assert not any(d.endswith("/.git") or "/.git/" in d for d in listed), listed
    assert not any(d.startswith(str(beta) + "/") for d in listed), "no descent into a repository"
    assert str(scratch / "deeper") in listed, "a plain subdirectory is walked"


def test_collect_uses_a_given_repo_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`collect(cwd, scratch, services, repos=)` reads the given map and walks nothing,
    so `run_multirepo_trial` computes the map once per trial; without `repos` it walks."""
    cwd = tmp_path / "trial" / "svc-alpha"
    cwd.mkdir(parents=True)
    _git("init", "-q", "-b", "master", ".", cwd=cwd)
    (cwd / "a.py").write_text("one\n")
    _git("add", "-A", ".", cwd=cwd)
    _git("commit", "-q", "-m", "init", cwd=cwd)
    (cwd / "new.py").write_text("added\n")
    scratch = tmp_path / "trial" / "scratch"
    scratch.mkdir()

    def stop(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("collect walked although a repo map was given")

    monkeypatch.setattr(multirepo, "cloned_repos", stop)
    diff, touched = collect(cwd, scratch, ["svc-alpha"], repos={"svc-alpha": cwd})
    assert touched == ["svc-alpha"] and "svc-alpha/new.py" in diff

    monkeypatch.undo()
    diff2, touched2 = collect(cwd, scratch, ["svc-alpha"])
    assert (diff2, touched2) == (diff, touched), "the default walks and agrees"
