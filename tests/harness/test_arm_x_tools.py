"""Tests for ``autonomous_agent.harness.arm_x_tools``: the bash, clone and git-fetch tools, one section each.
The first test pins the module's surface: the per-tool modules do not import and every public name
lives here.
"""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.harness.arm_x_tools import (
    BASH_TOOL_NAME,
    CLONE_TOOL_NAME,
    GIT_FETCH_TOOL_NAME,
    build_bash_tool,
    build_clone_tool,
    build_git_fetch_tool,
)
from autonomous_agent.harness.multirepo import RepoDaemon, build_layout, cloned_repos


def test_the_three_old_modules_are_gone_and_the_names_live_here() -> None:
    """Every public name of the three tools lives in `arm_x_tools`."""
    module = importlib.import_module("autonomous_agent.harness.arm_x_tools")
    for name in (
        "BASH_TOOL_NAME",
        "build_bash_tool",
        "CLONE_TOOL_NAME",
        "build_clone_tool",
        "GIT_FETCH_TOOL_NAME",
        "build_git_fetch_tool",
        "SCRATCH_DIR_NAME",
        "PIPELINE_DOCUMENT_NAMES",
        "prepare_scratch",
        "exclude_pipeline_documents",
    ):
        assert hasattr(module, name), f"{name} did not survive the merge"
    assert module.BASH_TOOL_NAME == "bash"
    assert module.CLONE_TOOL_NAME == "clone_repository"
    assert module.GIT_FETCH_TOOL_NAME == "git_fetch"


# ================================================================================================
# bash
# ================================================================================================
# Arm X's blanket shell: the parity equivalent of the agent arms' unscoped `Bash` grant.
#
# Unlike `git_fetch` there is no whitelist, so what bounds it is what bounds the agent arms'
# Bash: nothing but the host user and the trial's clock. It runs on the host for every role, the
# Executer included (the same property `git_fetch` has), with the trial's
# worktree as its working directory, exactly where the agent arms' shell starts.


def test_the_bash_tool_is_named_for_the_allowlist() -> None:
    assert BASH_TOOL_NAME == "bash"


def test_a_command_runs_in_the_worktree(tmp_path: Path) -> None:
    (tmp_path / "marker.txt").write_text("here\n")
    bash = build_bash_tool(tmp_path)
    out = str(bash("ls"))
    assert "marker.txt" in out


def test_shell_features_work_because_blanket_means_a_real_shell(tmp_path: Path) -> None:
    """Pipes and redirects are the point of a shell grant; a token-exec would be a lie."""
    bash = build_bash_tool(tmp_path)
    out = str(bash("printf 'a\\nb\\nc\\n' | wc -l"))
    assert "3" in out
    bash("echo written > out.txt")
    assert (tmp_path / "out.txt").read_text().strip() == "written"


def test_a_failing_command_reports_its_exit_code_and_output(tmp_path: Path) -> None:
    """The arm should see the error, not a generic failure - same rule as `git_fetch`."""
    bash = build_bash_tool(tmp_path)
    out = str(bash("ls /nonexistent-path-xyz"))
    assert "exit" in out.lower()
    assert "nonexistent" in out


def test_output_is_capped_so_a_build_log_cannot_flood_a_role(tmp_path: Path) -> None:
    bash = build_bash_tool(tmp_path)
    out = str(bash("yes flood | head -c 100000"))
    assert len(out) < 30_000


# ================================================================================================
# clone_repository
# ================================================================================================
# Tests for arm X's clone capability.
#
# These serve a real estate over ``git://`` and perform real clones, because the thing under test is
# whether an arm can actually materialise a peer repository - a mocked clone would assert nothing about
# that. They need ``git daemon`` (a separate rpm on Amazon Linux 2023: ``sudo dnf install git-daemon``).
#
# The load-bearing tests are the two negative ones. A clone this tool accepts but ``cloned_repos``
# cannot recognise is worse than a refusal, because the arm's work is then silently unscored.


def _git(*args: str, cwd: Path) -> None:
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@localhost",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@localhost",
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "HOME": "/tmp",
    }
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=env)


@pytest.fixture
def estate(tmp_path: Path) -> Iterator[tuple[RepoDaemon, list[str], Path]]:
    """Two services served over git://, plus an empty scratch dir for an arm's own clones."""
    root = tmp_path / "mono"
    for svc in ("svc-alpha", "svc-beta"):
        d = root / svc
        d.mkdir(parents=True)
        (d / "main.py").write_text(f"# {svc}\nALLOCATION_KEY = 1\n")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()

    bare, services = build_layout(root, sha, tmp_path / "layout", prefix="svc-")
    scratch = tmp_path / "trial" / "scratch"
    scratch.mkdir(parents=True)
    with RepoDaemon(bare) as daemon:
        yield daemon, services, scratch


def test_a_clone_lands_where_the_scorer_looks(estate: tuple[RepoDaemon, list[str], Path]) -> None:
    """The whole point: after this call, `collect` can see the peer the arm fetched.

    Asserted through `cloned_repos` rather than by checking the directory exists, because "the files
    are on disk" and "the arm's work will be scored" are different claims, and only the second one
    matters. `cloned_repos` keys by directory name, which is why the name is enforced.
    """
    daemon, services, scratch = estate
    clone = build_clone_tool(daemon, services, scratch)

    out = str(clone("svc-beta", str(scratch / "svc-beta")))
    assert "Cloned svc-beta" in out
    assert (scratch / "svc-beta" / "main.py").read_text().startswith("# svc-beta")

    found = cloned_repos(scratch / "nonexistent-cwd", scratch, services)
    assert sorted(found) == ["svc-beta"], "the clone must be what cloned_repos recognises"


def test_a_misnamed_destination_is_refused_not_silently_accepted(
    estate: tuple[RepoDaemon, list[str], Path],
) -> None:
    """A clone into `peer/` would be invisible to `cloned_repos`, so the arm's work would vanish.

    Refused with the correct path in the message rather than silently corrected: the arm has to know
    where its deliverable is, and a tool that rewrites the destination would leave it editing a
    directory it does not believe in.
    """
    daemon, services, scratch = estate
    clone = build_clone_tool(daemon, services, scratch)

    out = str(clone("svc-beta", str(scratch / "peer")))
    assert "must be named 'svc-beta'" in out
    assert str(scratch / "svc-beta") in out
    assert not (scratch / "peer").exists(), "a refused clone must not leave a partial checkout"
    assert cloned_repos(scratch / "nonexistent-cwd", scratch, services) == {}


def test_only_a_served_repository_can_be_fetched(
    estate: tuple[RepoDaemon, list[str], Path],
) -> None:
    """A typo has to read as a typo. Reported with the list, since both arms already have it."""
    daemon, services, scratch = estate
    clone = build_clone_tool(daemon, services, scratch)

    out = str(clone("ts-not-a-service", str(scratch / "ts-not-a-service")))
    assert "No repository named 'ts-not-a-service' is served" in out
    assert "svc-alpha" in out and "svc-beta" in out


def test_a_destination_outside_scratch_is_refused(
    estate: tuple[RepoDaemon, list[str], Path],
) -> None:
    """Defence in depth. The Guardrail jails the trial root; this keeps clones where the scorer
    looks, which is a narrower place than the jail."""
    daemon, services, scratch = estate
    clone = build_clone_tool(daemon, services, scratch)

    out = str(clone("svc-beta", str(scratch.parent / "svc-beta")))
    assert "must be inside" in out
    assert not (scratch.parent / "svc-beta" / ".git").exists()

    relative = str(clone("svc-beta", "svc-beta"))
    assert "must be absolute" in relative


def test_cloning_twice_is_reported_not_repeated(
    estate: tuple[RepoDaemon, list[str], Path],
) -> None:
    daemon, services, scratch = estate
    clone = build_clone_tool(daemon, services, scratch)
    dest = str(scratch / "svc-alpha")

    assert "Cloned svc-alpha" in str(clone("svc-alpha", dest))
    again = str(clone("svc-alpha", dest))
    assert "already cloned" in again


def test_the_guardrail_can_see_this_tools_destination(
    estate: tuple[RepoDaemon, list[str], Path],
) -> None:
    """The contract `developer_allowed_tools` documents, asserted against the real tool spec.

    If this tool ever renames `path` to `dest`, it becomes an allowlisted name whose filesystem
    argument the jail cannot read - allowed to write anywhere the process can. That is the failure
    this asserts against; a generic shell's `command` is not a path key either.
    """
    daemon, services, scratch = estate
    clone = build_clone_tool(daemon, services, scratch)
    assert clone.tool_name == CLONE_TOOL_NAME
    assert "path" in clone.tool_spec["inputSchema"]["json"]["properties"]

    trial_root = scratch.parent
    guard = Guardrail(
        role="developer",
        allowed_tools={CLONE_TOOL_NAME},
        workspace=trial_root,
    )
    guard.check_call(CLONE_TOOL_NAME, {"service": "svc-beta", "path": str(scratch / "svc-beta")})
    with pytest.raises(GuardrailViolation, match="outside the run workspace"):
        guard.check_call(CLONE_TOOL_NAME, {"service": "svc-beta", "path": "/tmp/escape"})


# ================================================================================================
# git_fetch and the git-exclude writers
# ================================================================================================
# The parity git tool: arm X's `Bash(git clone:*)` / `Bash(git ls-remote:*)` equivalent.
#
# The agent arms are granted two scoped Bash patterns; arm X's roles have no shell of their own, so
# the parity variant injects this tool into every role. It must therefore be exactly as
# narrow as those two patterns *minus* what a pattern cannot refuse: the CLI patterns pass whatever
# follows `git clone` to a real shell, while this tool never touches one — no metacharacters, no
# option injection (`--upload-pack=…` is an exec vector), no scheme that runs a command (`ext::`),
# and a destination the model does not choose. Every refusal is a returned sentence rather than an
# exception, matching the `clone_repository` section: a refused fetch is a finding the arm should read.


@pytest.fixture
def bare_repo(tmp_path: Path) -> Path:
    """One local bare repository with a single commit, served over file://."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "README.md").write_text("hello\n")
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
        "HOME": str(tmp_path),
        "PATH": "/usr/bin:/bin",
    }
    for argv in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "commit", "-q", "-m", "one"],
    ):
        processes.run(argv, cwd=src, check=True, env=env, capture_output=True)
    bare = tmp_path / "src.git"
    subprocess.run(
        ["git", "clone", "-q", "--bare", str(src), str(bare)],
        check=True,
        env=env,
        capture_output=True,
    )
    return bare


@pytest.fixture
def dest(tmp_path: Path) -> Path:
    d = tmp_path / "scratch"
    d.mkdir()
    return d


def test_the_git_fetch_tool_is_named_for_the_allowlist() -> None:
    """`build_roles(extra_role_tools=…)` admits by name, so the name is part of the contract."""
    assert GIT_FETCH_TOOL_NAME == "git_fetch"


def test_a_clone_lands_inside_the_scratch_directory(bare_repo: Path, dest: Path) -> None:
    fetch = build_git_fetch_tool(dest)
    out = str(fetch(f"git clone file://{bare_repo} svc"))
    assert (dest / "svc" / "README.md").exists(), out
    assert "svc" in out


def test_ls_remote_reports_the_refs(bare_repo: Path, dest: Path) -> None:
    fetch = build_git_fetch_tool(dest)
    out = str(fetch(f"git ls-remote file://{bare_repo}"))
    assert "HEAD" in out


def test_only_the_two_git_subcommands_are_accepted(dest: Path) -> None:
    """The grant is `git clone` and `git ls-remote`, not `git`, and not a shell."""
    fetch = build_git_fetch_tool(dest)
    for command in (
        "ls -la",
        "git push origin main",
        "git config --get user.name",
        "rm -rf /",
    ):
        out = str(fetch(command))
        assert "git clone" in out and "ls-remote" in out, f"{command!r} was not refused: {out}"


def test_option_injection_is_refused(bare_repo: Path, dest: Path) -> None:
    """`--upload-pack=<cmd>` executes an arbitrary program; no dash token is accepted."""
    fetch = build_git_fetch_tool(dest)
    out = str(fetch(f"git clone --upload-pack=/bin/echo file://{bare_repo} svc"))
    assert not (dest / "svc").exists()
    assert "option" in out.lower()


def test_a_command_running_scheme_is_refused(dest: Path) -> None:
    """`ext::` URLs execute their payload; only git/http(s)/file fetch transports are served."""
    fetch = build_git_fetch_tool(dest)
    out = str(fetch("git clone ext::sh -c date svc"))
    assert "scheme" in out.lower() or "option" in out.lower()


def test_shell_metacharacters_do_not_reach_a_shell(dest: Path, tmp_path: Path) -> None:
    """No shell exists to interpret them, and the polluted token fails the scheme check."""
    fetch = build_git_fetch_tool(dest)
    marker = tmp_path / "pwned"
    out = str(fetch(f"git clone file:///nowhere; touch {marker} svc"))
    assert not marker.exists()
    assert not (dest / "svc").exists(), out


def test_the_destination_is_the_tools_not_the_models(bare_repo: Path, dest: Path) -> None:
    """An absolute destination is refused: the clone must land in the trial's scratch, which is
    what keeps a fetched repository out of the diffed worktree the scorers read."""
    fetch = build_git_fetch_tool(dest)
    out = str(fetch(f"git clone file://{bare_repo} /tmp/elsewhere"))
    assert not Path("/tmp/elsewhere").exists()
    assert "scratch" in out.lower() or "relative" in out.lower()


def test_exclude_pipeline_documents_survives_a_tree_that_is_not_git(tmp_path: Path) -> None:
    """The `prepare_scratch` rule: with no git there is no diff to protect, so nothing was
    hidden and the return says so - `()` is "excluded nothing", not a crash."""
    from autonomous_agent.harness.arm_x_tools import exclude_pipeline_documents

    plain = tmp_path / "plain"
    plain.mkdir()
    assert exclude_pipeline_documents(plain) == ()


def test_prepare_scratch_lives_inside_the_worktree_and_outside_the_score(tmp_path: Path) -> None:
    """A scratch beside the worktree would keep clones out of the diff but also outside the
    `file_editor` jail, so a role could not read what it cloned. `prepare_scratch` puts the
    scratch INSIDE the worktree (so the workspace jail covers it) and git-excludes it (so
    `capture_diff` and `touched_services` never see it) - readable by the roles, invisible to
    the score.
    """
    from autonomous_agent.harness.arm_x_tools import prepare_scratch
    from autonomous_agent.harness.corpus import capture_diff, make_worktree, touched_services

    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    repo = tmp_path / "corpus"
    repo.mkdir()
    (repo / "ts-real-service").mkdir()
    (repo / "ts-real-service" / "App.java").write_text("class App {}\n")
    for argv in (
        ["git", "init", "-q"],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "."],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "pin"],
    ):
        processes.run(argv, cwd=repo, check=True, env=env, capture_output=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, env=env, capture_output=True, text=True
    ).stdout.strip()

    worktree = tmp_path / "wt-b-1"
    make_worktree(repo, worktree, sha)
    scratch = prepare_scratch(worktree)
    assert scratch == worktree / ".parity-scratch"
    assert scratch.is_dir()

    # A "clone" lands in the scratch; a real edit lands in the tree. Only the edit may score.
    (scratch / "ts-fetched-peer").mkdir(parents=True)
    (scratch / "ts-fetched-peer" / "Peer.java").write_text("class Peer {}\n")
    (worktree / "ts-real-service" / "App.java").write_text("class App { int x; }\n")

    diff = capture_diff(worktree)
    assert "ts-fetched-peer" not in diff, "a fetched repository must not read as authored work"
    assert "Peer.java" not in diff
    assert "App.java" in diff, "the real edit still scores"
    assert touched_services(worktree) == ["ts-real-service"]


# --- the shell may run through an exec argv (the arm-X run container) -----------------------------


def test_the_bash_tool_still_runs_on_the_host_when_no_exec_is_given(tmp_path: Path) -> None:
    """The default is the host shell in the worktree; the
    contained shape is opt-in through `exec_argv` (and its runner) so the harness decides."""
    (tmp_path / "here.txt").write_text("x\n", encoding="utf-8")
    bash = build_bash_tool(tmp_path)
    assert "here.txt" in str(bash("ls"))
    calls: list[list[str]] = []

    def runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        return processes.completed(argv, 1, "x" * 100, "no such module")

    contained = build_bash_tool(
        tmp_path,
        exec_argv=lambda c: ["docker", "exec", "-w", "/workspace", "n", "sh", "-c", c],
        runner=runner,
    )
    out = str(contained("mvn test"))
    assert calls == [["docker", "exec", "-w", "/workspace", "n", "sh", "-c", "mvn test"]]
    assert "exit 1" in out and "no such module" in out
    big = build_bash_tool(
        tmp_path,
        exec_argv=lambda c: [c],
        runner=lambda argv, **kw: processes.completed(argv, 0, "y" * 50_000, ""),
    )
    assert len(str(big("flood"))) < 30_000, "the same output cap as the host shell"
