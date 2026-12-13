"""A multi-repo estate: one pinned monorepo re-served as N independent git repos.

This module imports nothing from the product it helps to measure.

* **Corpus-specific values are parameters.** ``prefix`` is the directory prefix that makes a
  top-level directory a service, ``branch`` the branch a served repository carries and
  ``needle`` the string the isolation search looks for, so a different estate needs no edits.
  The layout directory is the caller's: ``dest`` is an argument.
* **The isolation assertion counts services.** ``isolation_report`` counts the **services** one
  search from the starting repository reaches; see it for the plausible checks that are
  tautologies.
* **The monorepo is reassembled by the harness.** Before the Maven gate the harness copies each
  cloned repository over its directory in a fresh worktree at the pin.

**Why this exists at all.** A monorepo checkout hands an agent free estate-wide
discovery: one ``grep -rln`` from the root reaches every service - a capability no
agent has against a real estate of separate remotes. Serving the repos over ``git://``
makes reading another repository cost a clone, which is the price a real remote
charges. The protocol choice is load-bearing: ``git daemon`` answers ``ls-remote``,
``fetch`` and ``clone`` and nothing else. Serving readable bare repos from disk instead
would leave ``git -C <bare> grep HEAD`` working and hand back the estate-wide search
the layout exists to remove.

**Wired into the A/B.** ``python -m autonomous_agent.harness.abx_harness --layout multirepo`` builds the
layout, starts the daemon and runs both arms through ``abx_harness.run_multirepo_trial``, which
starts each arm in a clone of the task's ``start_repo`` and diffs across every repository
that arm cloned. Reachability is a task property, not a module one: a task must declare
``start_repo`` or ``--layout multirepo`` refuses it. The reverse case
is warned rather than refused - a task with a ``start_repo`` run under ``--layout mono``
still runs, and says out loud that its discovery numbers are confounded.

The harness re-proves the isolation this module exists to create before it spends anything:
``abx_harness`` builds a throwaway workspace, runs ``isolation_report`` over it, writes the result
to ``isolation.json`` and aborts the run if one search reaches past its own repository or a
service is unserved. ``accounting.py`` also counts repositories cloned from the filesystem
rather than the transcript in this layout only, because a refused clone still leaves a
``git clone`` in the stream.

**What a number from this layout means.**

1. **Arm X pays the clone through a harness tool.** Arm B is given ``Bash`` for this layout
   (a peer service is reached by ``git clone git://...`` and nothing else). Arm X is given
   ``clone_repository`` (``autonomous_agent/harness/arm_x_tools.py``) under this layout and
   no other, injected through ``build_roles(extra_developer_tools=...)``, which defaults to
   empty. **That makes the capability the harness's, not the product's:** the shipped pipeline
   cannot fetch a repository, so a multirepo number describes arm X *plus a tool it does
   not ship* and has to be reported that way.
2. **Every arm is told where a cross-repo edit is written.** ``environment_preamble`` says a
   clone can be read *or changed* and that the clone is the deliverable for that repository,
   and ``collect`` scores diffs across every cloned repo.
3. **``repo_diff`` sees every way an arm can leave work behind.** It diffs
   against ``_diff_baseline``, the commit the repo was cloned at, which covers unstaged,
   staged, untracked (``add -A -N`` runs first) and committed work.
4. **A layout is rebuilt when its pin changes.** The
   layout directory holds a ``pin.json`` recording sha, prefix and branch; a missing or
   mismatched marker tears down ``bare`` and rebuilds, saying so on stderr, and a matching
   one keeps the fast path.
5. **``isolation_report`` names services.** ``services_outside_starting_repo`` carries service
   names, not hit paths - the service is the unit
   that discriminates a split estate from a monorepo.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    # Annotation only: `autonomous_agent.harness.corpus` imports `cloned_repos` from here, so a runtime import
    # would be a cycle; the members are read structurally (`name`, `branch`, `pinned_sha`).
    from autonomous_agent.harness.corpus import Member

BARE_DIRNAME = "bare"

#: The layout directory's record of what built it, so a re-pin cannot be served silently.
#: See ``build_layout``.
_PIN_FILENAME = "pin.json"

#: git's empty tree, the same value in every repository. The last-resort diff baseline;
#: see ``_diff_baseline``.
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

#: Fixed so an imported commit is reproducible rather than stamped with whoever ran it.
_COMMIT_ENV = {
    "GIT_AUTHOR_NAME": "corpus",
    "GIT_AUTHOR_EMAIL": "corpus@localhost",
    "GIT_COMMITTER_NAME": "corpus",
    "GIT_COMMITTER_EMAIL": "corpus@localhost",
}


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    env = {**os.environ, **_COMMIT_ENV}
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, env=env, check=False
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr[-800:]}")
    return proc.stdout


def service_names(corpus_root: Path, sha: str, *, prefix: str) -> list[str]:
    """Top-level directories matching ``prefix``, tracked at the pinned SHA.

    Read from the git tree rather than the working directory: a corpus cache can hold
    untracked copies of itself that a filesystem listing would pick up as services.
    """
    out = _git("ls-tree", "--name-only", sha, cwd=corpus_root)
    return sorted(
        n for n in (line.strip().rstrip("/") for line in out.splitlines()) if n.startswith(prefix)
    )


def _blob_map(corpus_root: Path, sha: str, service: str) -> dict[str, str]:
    """``{path-within-service: blob-sha}`` at the pinned SHA."""
    out = _git("ls-tree", "-r", sha, "--", service, cwd=corpus_root)
    mapping = {}
    for line in out.splitlines():
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) >= 3 and parts[1] == "blob":
            mapping[path[len(service) + 1 :]] = parts[2]
    return mapping


def _repo_blob_map(repo: Path) -> dict[str, str]:
    out = _git("ls-tree", "-r", "HEAD", cwd=repo)
    mapping = {}
    for line in out.splitlines():
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) >= 3 and parts[1] == "blob":
            mapping[path] = parts[2]
    return mapping


def _read_pin(dest: Path) -> dict[str, str] | None:
    """The pin a layout directory was built at, or ``None`` if it does not say."""
    marker = dest / _PIN_FILENAME
    if not marker.exists():
        return None
    try:
        loaded = json.loads(marker.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


#: The suffix of the estate directory the harness builds beside a corpus root. Not `-multirepo`:
#: `<cache>/<corpus>-multirepo/` can be shared with another tool, and a repository that tool
#: adds there would be served.
ESTATE_SUFFIX = "-abx-multirepo"
_DIRECTORY_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")


def estate_dir(corpus_root: Path, corpus_name: str) -> Path:
    """The directory the harness builds and serves a corpus's multirepo estate from: beside the
    corpus root, named `<corpus_name>-abx-multirepo`, written by the harness only. A registered
    corpus whose name is not a directory name (`billing-api@main`) takes its derived name,
    the one its corpus root carries."""
    if not _DIRECTORY_NAME.fullmatch(corpus_name):
        # Imported here: only a registered corpus has such a name, and the product then is loaded.
        from autonomous_agent.corpus_registry import registry

        corpus_name = registry.dir_name(corpus_name)
    return corpus_root.parent / f"{corpus_name}{ESTATE_SUFFIX}"


def stray_repositories(bare: Path, services: Sequence[str]) -> list[str]:
    """Every `bare/<name>.git` that is not one of `services`, sorted."""
    wanted = set(services)
    if not bare.exists():
        return []
    return sorted(
        p.name[: -len(".git")] for p in bare.glob("*.git") if p.name[: -len(".git")] not in wanted
    )


def stray_refusal(bare: Path, services: Sequence[str]) -> str | None:
    """`None` when the estate is exactly `services`, else the refusal naming the strays."""
    strays = stray_repositories(bare, services)
    if not strays:
        return None
    return (
        f"estate {bare} holds {len(strays)} bare repositor{'y' if len(strays) == 1 else 'ies'} that "
        f"{'is' if len(strays) == 1 else 'are'} not a service of the corpus: {', '.join(strays)} - "
        "something other than the harness wrote into its estate directory; remove them or the "
        "directory, the next run rebuilds it"
    )


def build_layout(
    corpus_root: Path,
    sha: str,
    dest: Path,
    *,
    prefix: str,
    branch: str = "master",
) -> tuple[Path, list[str]]:
    """Materialise one bare repo per service under ``dest/bare``. Idempotent.

    Returns ``(bare_dir, service_names)``. Content is asserted byte-identical to the
    monorepo tree by comparing git blob ids: a blob id is a content hash, so equal ids
    are equal bytes, and comparing the full maps catches extra files as well as missing
    and changed ones.

    Idempotence is *conditional on the pin*. The
    layout directory records the ``sha``, ``prefix`` and ``branch`` it was built from in
    ``pin.json``; when that record is missing or differs from what is being asked for, the
    served repos are torn down and rebuilt and a line saying so goes to stderr. When it
    matches, the cheap per-service skip stands and nothing is re-archived - which is the
    whole point of the directory persisting between runs.

    All three fields matter, not just the sha: ``prefix`` decides which directories became
    services and ``branch`` decides the branch name a clone lands on, so a layout built
    with either of the others is as wrong for this caller as one built at another commit.
    The rebuild removes ``bare`` wholesale rather than per service, because a re-pin can
    *delete* a service and a surviving ``<svc>.git`` would go on being served and counted
    against ``all_services_served``.
    """
    services = service_names(corpus_root, sha, prefix=prefix)
    bare = dest / BARE_DIRNAME
    want = {"sha": sha, "prefix": prefix, "branch": branch}
    have = _read_pin(dest)
    if have != want:
        existing = sorted(bare.glob("*.git")) if bare.exists() else []
        if existing:
            was = (
                f"pin {have['sha'][:8]} prefix {have['prefix']!r} branch {have['branch']!r}"
                if have and {"sha", "prefix", "branch"} <= have.keys()
                else "an unrecorded pin"
            )
            print(
                f"multirepo: {dest} holds {len(existing)} repos built at {was}; forcing a "
                f"rebuild at pin {sha[:8]} prefix {prefix!r} branch {branch!r}",
                file=sys.stderr,
            )
        shutil.rmtree(bare, ignore_errors=True)
        (dest / _PIN_FILENAME).unlink(missing_ok=True)

    bare.mkdir(parents=True, exist_ok=True)
    staging = dest / "_staging"

    for svc in services:
        target = bare / f"{svc}.git"
        if target.exists() and (target / "HEAD").exists():
            continue
        work = staging / svc
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)

        # `git archive | tar -x` reproduces the tree byte-for-byte.
        archive = subprocess.run(
            ["git", "archive", "--format=tar", f"{sha}:{svc}"],
            cwd=corpus_root,
            capture_output=True,
            check=True,
        )
        subprocess.run(["tar", "-xf", "-"], cwd=work, input=archive.stdout, check=True)

        _git("init", "-q", "-b", branch, ".", cwd=work)
        _git("add", "-A", ".", cwd=work)
        _git("commit", "-q", "-m", f"Import {svc} at {sha[:8]} from the corpus", cwd=work)

        expected = _blob_map(corpus_root, sha, svc)
        actual = _repo_blob_map(work)
        if expected != actual:
            missing = sorted(set(expected) - set(actual))[:5]
            changed = sorted(p for p in set(expected) & set(actual) if expected[p] != actual[p])[:5]
            raise RuntimeError(
                f"{svc}: content is not byte-identical to {sha[:8]} "
                f"(missing {missing}, differing {changed})"
            )
        if target.exists():
            shutil.rmtree(target)
        _git("clone", "--bare", "-q", str(work), str(target))
        shutil.rmtree(work)

    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    (dest / "repos.txt").write_text("\n".join(services) + "\n", encoding="utf-8")
    # Written last, and only on the success path: a build that raised part-way through
    # must not leave behind a marker claiming the estate is at this pin.
    (dest / _PIN_FILENAME).write_text(json.dumps(want, indent=2) + "\n", encoding="utf-8")
    return bare, services


def _polyrepo_digest(members: Sequence[Member]) -> str:
    """sha256 over the sorted ``<name>:<sha>`` lines: one value for one set of pins, whatever the
    order they were listed in."""
    lines = sorted(f"{member.name}:{member.pinned_sha}" for member in members)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def build_polyrepo_layout(
    corpus_root: Path, members: Sequence[Member], dest: Path
) -> tuple[Path, list[str]]:
    """Serve every member of a polyrepo corpus as ``dest/bare/<name>.git``.

    Returns ``(bare_dir, service_names)`` like ``build_layout``; the services are the members' names.
    Each served repository is a ``git clone --bare`` of the harness's own clone
    ``<corpus_root>/<name>`` - the shallow checkout ``ensure_corpus`` leaves detached at the pin,
    which a bare clone of a local path reproduces (git drops the hardlink shortcut for a shallow
    source and copies its ``shallow`` boundary) - with ``refs/heads/<branch>`` set to the pin and
    ``HEAD`` pointing at that branch, because a bare clone of a detached checkout has no branch
    of its own and a ``git clone git://…/<name>.git`` must land on the repository's real branch
    name (``main``/``master``/``develop``) at ``pinned_sha``.

    The marker is ``build_layout``'s idea with a different content: ``pin.json`` holds
    ``{"kind": "polyrepo", "count": n, "digest": sha256 over the sorted "<name>:<sha>" lines}``,
    so one moved pin, one added or one removed repository all read as a different estate. A
    missing or different marker tears ``bare`` down wholesale and says so on stderr (a surviving
    ``<name>.git`` of a removed member would go on being served and counted against
    ``all_services_served``); a matching one keeps the per-repository skip. ``repos.txt`` then
    ``pin.json`` are written last and only on success, the order ``build_layout`` keeps.
    """
    services = [member.name for member in members]
    bare = dest / BARE_DIRNAME
    digest = _polyrepo_digest(members)
    want: dict[str, Any] = {"kind": "polyrepo", "count": len(members), "digest": digest}
    have = _read_pin(dest)
    if have != want:
        existing = sorted(bare.glob("*.git")) if bare.exists() else []
        if existing:
            recorded = have.get("digest") if have else None
            was = (
                f"digest {recorded[:12]}"
                if isinstance(recorded, str) and recorded
                else "an unrecorded pin"
            )
            print(
                f"multirepo: {dest} holds {len(existing)} repos built at {was}; forcing a "
                f"rebuild at digest {digest[:12]}",
                file=sys.stderr,
            )
        shutil.rmtree(bare, ignore_errors=True)
        (dest / _PIN_FILENAME).unlink(missing_ok=True)

    bare.mkdir(parents=True, exist_ok=True)
    for member in members:
        target = bare / f"{member.name}.git"
        if (target / "HEAD").exists():
            continue
        if target.exists():
            shutil.rmtree(target)
        source = corpus_root / member.name
        sha = member.pinned_sha
        try:
            _git("clone", "--bare", "-q", str(source), str(target))
            _git("update-ref", f"refs/heads/{member.branch}", sha, cwd=target)
            _git("symbolic-ref", "HEAD", f"refs/heads/{member.branch}", cwd=target)
        except RuntimeError as exc:
            raise RuntimeError(
                f"{member.name}: could not be served from {source} at {sha[:12]}: {exc}"
            ) from exc
        served = _git("rev-parse", f"refs/heads/{member.branch}", cwd=target).strip()
        if served != sha:
            raise RuntimeError(
                f"{member.name}: refs/heads/{member.branch} is {served}, not the pin {sha}"
            )

    (dest / "repos.txt").write_text("\n".join(services) + "\n", encoding="utf-8")
    # Last, and only on the success path - see `build_layout`.
    (dest / _PIN_FILENAME).write_text(json.dumps(want, indent=2) + "\n", encoding="utf-8")
    return bare, services


# --- serving ---------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class RepoDaemon:
    """``git daemon`` over loopback. Clone and ls-remote only - no remote grep."""

    def __init__(self, bare: Path, port: int | None = None) -> None:
        self.bare = bare
        self.port = port or _free_port()
        self.proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self.proc = subprocess.Popen(
            [
                "git",
                "daemon",
                "--reuseaddr",
                "--export-all",
                f"--base-path={self.bare}",
                f"--port={self.port}",
                "--listen=127.0.0.1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            with socket.socket() as s:
                s.settimeout(0.5)
                if s.connect_ex(("127.0.0.1", self.port)) == 0:
                    return self
            if self.proc.poll() is not None:
                err = (self.proc.stderr.read() if self.proc.stderr else b"") or b""
                raise RuntimeError(f"git daemon exited: {err.decode()[-500:]}")
            # Readiness poll on a bounded retry, not a debug leftover.
            time.sleep(0.2)
        raise RuntimeError(f"git daemon did not accept connections on {self.port}")

    def __exit__(self, *exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)

    def url(self, service: str) -> str:
        return f"git://127.0.0.1:{self.port}/{service}.git"

    def clone(self, service: str, into: Path) -> Path:
        into.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "-q", self.url(service), str(into))
        return into


# --- what the agent is told ------------------------------------------------


#: The backend word `autonomous_agent.config.BACKEND_AGENTCORE` spells - a literal here so this
#: module keeps importing nothing of the product.
AGENTCORE_BACKEND = "agentcore"
#: The other backend word: the `[local]` scope of the project file.
DOCKER_BACKEND = "docker"


class BareRemote:
    """The estate served by the **file protocol**: `RepoDaemon`'s four members and no process.

    On AgentCore every
    role, fan-out child and agent arm is its own session - another microVM - so a daemon on the
    orchestrator session's loopback is out of their reach, and the images carry no `git-daemon` at all.
    Every
    runtime mounts the shared EFS access point at `/mnt/aa`, so the bare mirrors themselves are the
    remote: `url` is a bare repository's path and `clone` is `git clone <path>`. The read-only promise
    the daemon makes (no `receive-pack`) is the harness's to keep here: nothing writes into `bare`.
    """

    port: int | None = None

    def __init__(self, bare: Path) -> None:
        self.bare = bare

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def url(self, service: str) -> str:
        return str(self.bare / f"{service}.git")

    def clone(self, service: str, into: Path) -> Path:
        into.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "-q", self.url(service), str(into))
        return into


def estate_transport(backend: str | None) -> str:
    """`file` on AgentCore, `daemon` otherwise - the word `run-meta.json` records (`estate_transport`)."""
    # `[harness] estate_transport` by scope, under the operator's overlay. Imported here, never
    # at module level: `autonomous_agent.harness.corpus` imports this module and loads without the product package.
    from autonomous_agent.harness import harness_config

    scope = AGENTCORE_BACKEND if backend == AGENTCORE_BACKEND else DOCKER_BACKEND
    return str(harness_config.value("estate_transport", scope))


def estate_remote(bare: Path, *, backend: str | None) -> RepoDaemon | BareRemote:
    """The remote a multirepo run serves its estate through, chosen once per run by the backend."""
    return BareRemote(bare) if estate_transport(backend) == "file" else RepoDaemon(bare)


def environment_preamble(start: str, daemon: RepoDaemon, services: list[str], scratch: Path) -> str:
    """Appended verbatim to the task prompt in **both** arms.

    This is the layout affordance, not the task: it says where the estate is and how to
    reach it. An arm is constrained (contents cost a clone), not crippled - it can
    enumerate every repository and fetch any of them. Repository *names* are public to
    both arms, because a real engineer can list their organisation's repos.

    The text says a clone can be read *or changed*, and where a cross-repo edit belongs:
    ``collect`` scores a diff in every repository the arm cloned, and an affordance scored
    without being described would measure whether an arm guessed rather than whether it could
    do the work.

    "read-only" describes the ``git://`` endpoint, not the clone: ``git daemon`` without
    ``--enable=receive-pack`` refuses a push, so an arm cannot alter the estate, and the
    clone under ``scratch`` is the only place its change can live. That is why the next
    sentence names the clone as the deliverable instead of leaving "change them" to be
    reconciled with "read-only" by the reader.
    """
    return (
        "\n\n---\n"
        f"Working environment. You are in a checkout of the repository `{start}`, one of "
        f"{len(services)} repositories owned by this organisation. Each is a separate "
        "repository: searching your working directory reaches this repository only.\n\n"
        f"The other repositories are served read-only at `git://127.0.0.1:{daemon.port}/<name>.git`. "
        f"You can clone any of them under `{scratch}` to read or change them; you cannot "
        "search a repository's contents without cloning it first.\n\n"
        "Make changes to another repository inside your clone of it - that clone is the "
        "deliverable for that repository, exactly as a branch in it would be.\n\n"
        "The organisation's repositories are:\n" + "\n".join(f"- {s}" for s in services) + "\n"
    )


def contained_preamble(start: str, services: list[str], *, estate: str, scratch: str) -> str:
    """`environment_preamble` for a **contained** agent arm.

    The arm runs in a container (or an AgentCore session) where the loopback ``git daemon`` is not
    reachable - docker's bridge network makes ``127.0.0.1`` the container itself - so the way in is the
    estate's bare mirrors themselves: ``git clone <estate>/<name>.git``, the file protocol over a
    read-only bind (``ArmMounts.estate`` at ``CONTAINER_ESTATE``), which is the daemon's read-only
    promise restated as a mount option. ``estate`` and ``scratch`` are **display strings** the caller
    renders per backend: the container paths under docker, the real paths under a launcher (the shared
    file system sits at the same place on both sides). The sentences are ``environment_preamble``'s -
    the clone-is-the-deliverable one included - so the two arms read the same affordance whatever the
    layout's transport.
    """
    return (
        "\n\n---\n"
        f"Working environment. You are in a checkout of the repository `{start}`, one of "
        f"{len(services)} repositories owned by this organisation. Each is a separate "
        "repository: searching your working directory reaches this repository only.\n\n"
        f"The other repositories are available read-only as bare git repositories: "
        f"`git clone {estate}/<name>.git` under `{scratch}` to read or change one; you cannot "
        "search a repository's contents without cloning it first.\n\n"
        "Make changes to another repository inside your clone of it - that clone is the "
        "deliverable for that repository, exactly as a branch in it would be.\n\n"
        "The organisation's repositories are:\n" + "\n".join(f"- {s}" for s in services) + "\n"
    )


def mono_preamble(services: list[str]) -> str:
    """The working-environment block of the **mono** layout, appended verbatim to the task prompt of
    every arm: the names-only listing the two preambles above end with, under
    the same heading, so a rule that keys on "the repositories your working environment lists" reads
    one thing on both layouts. Names only - the tree is already the arm's working directory, so there
    is no path, transport or clone to state, and nothing an arm without a store could not use. No
    names is no block (`""`), and the prompt is then the task's own text.
    """
    if not services:
        return ""
    return (
        "\n\n---\n"
        f"Working environment. You are in a checkout of one repository that holds {len(services)} "
        "services of this organisation, each in a top-level directory of its own and each listed "
        "here as a repository; all of them are in your working directory.\n\n"
        "The organisation's repositories are:\n" + "\n".join(f"- {s}" for s in services) + "\n"
    )


#: What every **agent arm** is told about cost, one `(key, sentence)` per row, in the order they
#: are sent. The
#: text is the same for every agent arm on every layout and backend - the arms differ only by the
#: knowledge store - and is no part of the pipeline's text. Each sentence names a habit that costs
#: a session context or time: whole-file reads, whose result text is re-read on every later turn;
#: independent reads issued one per turn, each turn re-reading the whole context; whole-tree
#: builds beside scoped compiles and tests; and a whole-tree build that stops at the first failing
#: module and has to be run again. Short on purpose: an agent re-reads this on every turn.
ARM_COST_BRIEF: tuple[tuple[str, str], ...] = (
    (
        "AA-796",
        (
            "Read the lines you need - a line range, or a search for them - rather than printing a "
            "whole file: every result stays in your context for the rest of the session."
        ),
    ),
    (
        "AA-797",
        (
            "When several reads, searches or lookups do not depend on each other's results, issue "
            "them together in one turn."
        ),
    ),
    (
        "AA-831",
        (
            "Between whole-tree builds, compile and test only the modules you changed and those "
            "that use what you changed; build the whole tree at most once, at the end."
        ),
    ),
    (
        "AA-841",
        (
            "Let a whole-tree build continue past a module that fails, so that one run reports "
            "every failure."
        ),
    ),
)
#: The words the block opens with; a text without them carries no brief.
ARM_COST_BRIEF_HEADING = "Working economically."


def arm_cost_brief() -> str:
    """The agent arms' cost block: the heading and `ARM_COST_BRIEF`'s sentences, one paragraph."""
    return " ".join([ARM_COST_BRIEF_HEADING, *(sentence for _, sentence in ARM_COST_BRIEF)])


def arms_text(preamble: str) -> str:
    """What an agent arm's prompt ends with: the layout's working-environment block (`preamble`,
    kept byte for byte) and then `arm_cost_brief()` as a paragraph of its own. A layout with no
    block (`""`) gets the brief under the rule a block opens with. The one writer of the arms'
    text: both layouts call it, and `environment-preamble-arms.txt` holds its result."""
    return f"{preamble or chr(10) * 2 + '---'}\n{arm_cost_brief()}\n"


# --- trial workspace -------------------------------------------------------


def members_of(bare: Path, services: list[str], start: str) -> list[dict[str, object]]:
    """The members of a local-first multirepo origin: one `{repo, dest, source, pin, eager}` per
    service - `dest` the start repository's own name or `scratch/<repo>` (`prepare_workspace`'s
    layout), `source` the bare mirror `<bare>/<repo>.git`, `pin` its HEAD, `eager` for the start
    only. The shape `extensions.agentcore.local_tree.Member.from_json` reads. A mirror absent from
    `bare` pins `""` (`Member.pin` empty = the mirror's HEAD at clone time)."""
    members: list[dict[str, object]] = []
    for repo in services:
        mirror = bare / f"{repo}.git"
        members.append(
            {
                "repo": repo,
                "dest": repo if repo == start else f"scratch/{repo}",
                "source": str(mirror),
                "pin": _git("rev-parse", "HEAD", cwd=mirror).strip() if mirror.is_dir() else "",
                "eager": repo == start,
            }
        )
    return members


def prepare_workspace(daemon: RepoDaemon | BareRemote, start: str, root: Path) -> tuple[Path, Path]:
    """Clone the starting repo and make a scratch dir for the agent's own clones."""
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    cwd = daemon.clone(start, root / start)
    scratch = root / "scratch"
    scratch.mkdir()
    return cwd, scratch


def _is_repo(path: Path) -> bool:
    return (path / ".git").exists()


#: Directories the repository finder never enters: an installed Node clone's dependency tree -
#: tens of thousands of entries, none of them a clone of the estate - and git's own store.
PRUNED_DIRS: frozenset[str] = frozenset({"node_modules", ".git"})


def cloned_repos(cwd: Path, scratch: Path, services: list[str]) -> dict[str, Path]:
    """Every repository the arm actually has on disk, keyed by service name.

    Filesystem truth, not transcript truth: a refused clone still leaves a `git clone`
    in the stream, so counting attempts from the transcript and completions from here is
    what makes a silently-denied capability visible instead of merely quiet. Nested
    clones count - an arm that clones into a subdirectory has still paid for the repo.

    **Walked with pruning.** ``os.walk`` prunes ``PRUNED_DIRS`` in place and stops at a
    repository: a clone under a plain
    subdirectory (``scratch/deeper/<repo>``) is still found, a ``.git`` inside ``node_modules`` or
    inside another clone is never reached, and the walk lists a few directories rather than the
    dependency trees - on a shared file system a full walk of them takes minutes.
    ``collect(..., repos=)`` takes the map so a trial computes it once.
    """
    found: dict[str, Path] = {}
    if _is_repo(cwd):
        found[cwd.name] = cwd
    if not scratch.exists():
        return found
    for dirpath, dirnames, filenames in os.walk(scratch, topdown=True):
        here = Path(dirpath)
        # `.git` is a directory in a clone and a file in a linked worktree; the scratch root itself
        # is never a repository.
        is_repo = here != scratch and (".git" in dirnames or ".git" in filenames)
        if is_repo:
            # A repository: record it when it is one of the estate's and look no further inside.
            # A clone in a directory not named after a service is keyed on its origin URL's
            # basename minus `.git`; one git call, only for an unknown name; no origin or no
            # match -> skipped.
            name = here.name
            if name not in services:
                origin = _git(
                    "-C", str(here), "config", "--get", "remote.origin.url", check=False
                ).strip()
                name = origin.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
                name = name.removesuffix(".git")
            if name in services:
                found.setdefault(name, here)
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if d not in PRUNED_DIRS)
    return found


def _diff_baseline(repo: Path) -> str:
    """The revision ``repo_diff`` scores against: the commit the repo was cloned at.

    An arm may leave its work unstaged, staged, untracked or committed, and nothing in
    the preamble tells it which. Only a *commit* baseline reaches all four, so the
    question is which commit, and the answer has to survive a repo that was never cloned.

    The order is deliberate:

    1. ``@{upstream}`` - the tracking ref of the branch the arm is actually on. Most
       correct where it exists, and it survives a remote that is not named ``origin``.
    2. ``refs/remotes/origin/HEAD`` - what ``git clone`` writes. Needed because an arm
       that commits on a *new* branch has no upstream, and that is a normal thing for an
       agent told to make a change to do.
    3. ``HEAD``. A repo with no remote carries no record of where it started, so this
       scores everything uncommitted and nothing committed. The repo's root commit would be
       worse: in this layout it happens to be
       the import commit, but in any repo with real history it would score the entire
       repository as the arm's change, and a false estate-sized diff is harder to
       notice than a missing one.
    4. The empty tree, when even ``HEAD`` does not resolve. A repo an arm created itself
       and has not committed in has an unborn ``HEAD``, and ``git diff HEAD`` on one is
       an error, not an empty diff - which would swallow the whole of that arm's
       work. Against the empty tree every file reads as added, which for a repo with no
       commits is exactly true.
    """
    for ref in ("@{upstream}", "refs/remotes/origin/HEAD", "HEAD"):
        out = _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=repo, check=False)
        if out.strip():
            return out.strip()
    return _EMPTY_TREE


#: The Developers' build lock at a repository's root - the literal of
#: `autonomous_agent.config.BUILD_LOCK_FILE`, spelled here because this module must import nothing from the
#: product package.
BUILD_LOCK_FILE = ".aa-build.lock"
#: The Node test reports a run writes - the literal of
#: `autonomous_agent.toolchain.NODE.report_globs`, spelled here for the same reason as `BUILD_LOCK_FILE`.
#: A report is the run's output, not a change (a dependency's jest-junit `test/results/junit.xml`
#: would otherwise be scored as overreach). Only
#: the report globs - a deliberately edited source file (`src/junit.js`) is never matched.
TEST_REPORT_GLOBS: tuple[str, ...] = ("**/test/results/*.xml", "**/junit*.xml", "**/xunit*.xml")
#: The git pathspecs that keep `TEST_REPORT_GLOBS` out of a tracked diff (`:(exclude,glob)`: `**/`
#: matches zero or more directories, `*` never crosses a `/`).
EXCLUDE_TEST_REPORTS: tuple[str, ...] = tuple(f":(exclude,glob){g}" for g in TEST_REPORT_GLOBS)


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A git `glob` pathspec as a regex: `**/` = zero or more directories, `*` = within one segment."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


_TEST_REPORT_RES = tuple(_glob_regex(g) for g in TEST_REPORT_GLOBS)

#: The run's own directories, at any depth: the pipeline's `.aa/` and a child's
#: `.parity-scratch/` copy of the tree - the run's furniture, never a change.
RUN_DIRECTORIES: tuple[str, ...] = (".aa", ".parity-scratch")
#: The git pathspecs that keep `RUN_DIRECTORIES` out of a tracked diff, at the root and nested.
EXCLUDE_RUN_DIRECTORIES: tuple[str, ...] = tuple(
    f":(exclude,glob)**/{name}/**" for name in RUN_DIRECTORIES
)
#: **The one diff exclusion list**: what no diff writer reports, on any arm or
#: backend - the build lock at a tree's root, the run's directories and the test reports at any depth.
#: `corpus.capture_diff` and `repo_diff` read it from here; `local_tree` (which imports nothing from
#: the harness) spells it again, to the same values.
DIFF_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "root_files": (BUILD_LOCK_FILE,),
    "directories": RUN_DIRECTORIES,
    "globs": TEST_REPORT_GLOBS,
}


def is_run_furniture(rel: str) -> bool:
    """Whether a tree-relative path is the run's furniture (`DIFF_EXCLUSIONS`): the root build lock, a
    path under a run directory, a test report - the untracked loops' twin of the exclude pathspecs.
    """
    parts = rel.split("/")
    return (
        rel == BUILD_LOCK_FILE
        or any(part in RUN_DIRECTORIES for part in parts[:-1])
        or is_test_report(rel)
    )


def is_test_report(rel: str) -> bool:
    """Whether a repository-relative path is a test report (`TEST_REPORT_GLOBS`) - the untracked
    loops' twin of `EXCLUDE_TEST_REPORTS`."""
    return any(rx.match(rel) for rx in _TEST_REPORT_RES)


#: Directories a build or the pipeline writes into a clone: Maven's `target/`, a Node
#: install's `node_modules/`, the pipeline's own `.aa/`, a child's `.parity-scratch/` copy of the
#: tree. A repository split out of a reactor has no copy of
#: the reactor's `.gitignore`, so without these every untracked build file is intent-added into the diff.
BUILD_OUTPUT_IGNORES: tuple[str, ...] = ("target/", "node_modules/", ".aa/", ".parity-scratch/")


def _ignore_build_output(repo: Path) -> None:
    """Append `BUILD_OUTPUT_IGNORES` to the clone's own `.git/info/exclude` (once): an ignore rule
    applies to untracked paths only, so an edited tracked file under any of them still diffs."""
    exclude = repo / ".git" / "info" / "exclude"
    if not (repo / ".git").is_dir():
        return
    exclude.parent.mkdir(parents=True, exist_ok=True)
    have = exclude.read_text(encoding="utf-8").splitlines() if exclude.exists() else []
    missing = [p for p in BUILD_OUTPUT_IGNORES if p not in have]
    if missing:
        with exclude.open("a", encoding="utf-8") as handle:
            handle.write("".join(f"{p}\n" for p in missing))


def repo_diff(repo: Path) -> str:
    """Diff since the cloned-at commit, including untracked files, paths service-prefixed.

    The diff is taken against ``_diff_baseline``, which resolves to the commit the clone
    started from, so a committed change and a fully staged one are both reported.

    ``add -A -N`` runs first: intent-to-add is what puts an untracked file in the
    index, and a diff against a commit only reports paths the index knows about.
    """
    _ignore_build_output(repo)
    _git("add", "-A", "-N", ".", cwd=repo, check=False)
    # The Developers' build lock is the run's furniture, not a change; a Node
    # test report is the run's output, not a change.
    raw = _git(
        "diff",
        "--no-color",
        _diff_baseline(repo),
        "--",
        ".",
        f":(exclude){BUILD_LOCK_FILE}",
        *EXCLUDE_TEST_REPORTS,
        *EXCLUDE_RUN_DIRECTORIES,
        cwd=repo,
        check=False,
    )
    if not raw:
        return ""
    prefix = repo.name
    out = []
    for line in raw.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            head, path = line[:6], line[6:]
            out.append(f"{head}{prefix}/{path}")
        elif line.startswith("diff --git "):
            out.append(line.replace(" a/", f" a/{prefix}/").replace(" b/", f" b/{prefix}/"))
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def collect(
    cwd: Path,
    scratch: Path,
    services: list[str],
    repos: Mapping[str, Path] | None = None,
) -> tuple[str, list[str]]:
    """Combined diff across every repo, and the services actually changed.

    The combined diff is shaped like a monorepo diff (``svc/src/...``) so scoring does
    not need to know which layout produced it. ``repos`` is the map
    ``cloned_repos`` already computed for the trial; ``None`` walks here.
    """
    diffs, touched = [], []
    found = cloned_repos(cwd, scratch, services) if repos is None else repos
    for svc, repo in sorted(found.items()):
        d = repo_diff(repo)
        if d.strip():
            diffs.append(d)
            touched.append(svc)
    return "\n".join(diffs), sorted(touched)


# --- proving the premise ---------------------------------------------------


def _isolation_without_needle(cwd: Path, bare: Path, services: list[str]) -> dict[str, object]:
    others = set(services) - {cwd.name}
    nested = sorted(
        path.parent.relative_to(cwd).as_posix()
        for path in cwd.glob("*/.git")
        if path.parent.name in others
    )
    remotes = subprocess.run(
        ["git", "remote"], cwd=cwd, capture_output=True, text=True, check=False
    ).stdout.split()
    served = sorted(p.name[:-4] for p in bare.glob("*.git"))
    outside = sorted({Path(n).name for n in nested})
    return {
        "cwd": str(cwd),
        "cwd_repo": cwd.name,
        "needle": "",
        "attribution": "start_clone",
        "estate_wide_grep_from_cwd_hits": [],
        "services_reached": sorted({cwd.name, *outside}),
        "services_outside_starting_repo": outside,
        "reaches_only_starting_repo": not outside and len(remotes) <= 1,
        "bare_repos_served": len(served),
        "all_services_served": served == sorted(services),
        "start_clone": {"nested_repositories": nested, "remotes": remotes},
    }


def isolation_report(
    cwd: Path, bare: Path, services: list[str], *, needle: str, polyrepo: bool = False
) -> dict[str, object]:
    """Evidence that one search from the trial cwd cannot reach the estate.

    Run before spending on trials: the whole experiment rests on this being true.

    The unit that discriminates is the **service**. Two checks that look correct are
    tautologies:

    1. Filtering ``grep -rl <needle> .`` for hits *not* starting ``./``.
       Grep prefixes every path with the search root, so nothing ever matches and the
       assertion is True for a monorepo as readily as for a split estate.
    2. Resolving each hit and asking whether it lies inside ``cwd``: a grep rooted at
       ``cwd`` cannot return
       anything outside it. Asking which *git repository* contains the hit fails too -
       a monorepo is one repository, so every hit shares it.

    What actually differs is how many **services** one search reaches: in a split
    estate, one; in a monorepo, as many as contain the needle. So each hit is
    attributed to a service by its leading path component, and the premise holds only
    if the set of services reached is a subset of the starting one.

    ``services_outside_starting_repo`` holds the names of the services one search reached
    past its own repository.

    ``polyrepo``: the leading-component rule proves a *split* monorepo. A polyrepo
    corpus's start clone is one real repository, so every hit is its own and a subdirectory that shares
    a name with another member is not a reach.
    Under ``polyrepo=True`` every hit is attributed to ``cwd.name`` and the report
    carries ``attribution: "cwd"``; the default keeps the rule above and carries ``"leading_component"``.
    The daemon-serving checks (``bare_repos_served``, ``all_services_served``) hold for both.

    ``needle=""``: a registered corpus names no identifier present in every
    repository, so nothing is grepped. The probe then checks what it can without one - every
    repository is served, and the start clone holds exactly the start repository: no directory under
    it is another repository of the estate with a git directory of its own, and it has no remote but
    its own. The report carries ``attribution: "start_clone"`` and a ``start_clone`` block.
    """
    if not needle:
        return _isolation_without_needle(cwd, bare, services)
    proc = subprocess.run(
        ["grep", "-rl", needle, "."], cwd=cwd, capture_output=True, text=True, check=False
    )
    # `.split()` on whitespace already drops empty fields.
    hits = proc.stdout.split()

    known = set(services)
    reached: set[str] = set()
    for hit in hits:
        parts = [p for p in Path(hit).parts if p not in (".", "")]
        # A leading component that names a service means the hit belongs to that
        # service; otherwise the hit is a file of the repository we are standing in.
        if polyrepo:
            reached.add(cwd.name)
        else:
            reached.add(parts[0] if parts and parts[0] in known else cwd.name)
    outside = sorted(reached - {cwd.name})

    served = sorted(p.name[:-4] for p in bare.glob("*.git"))
    return {
        "cwd": str(cwd),
        "cwd_repo": cwd.name,
        "needle": needle,
        "attribution": "cwd" if polyrepo else "leading_component",
        "estate_wide_grep_from_cwd_hits": hits,
        "services_reached": sorted(reached),
        "services_outside_starting_repo": outside,
        "reaches_only_starting_repo": not outside,
        "bare_repos_served": len(served),
        "all_services_served": served == sorted(services),
    }
