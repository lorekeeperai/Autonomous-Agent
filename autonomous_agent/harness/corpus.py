"""The pinned corpus, and one detached worktree per trial.

The same corpus the sibling Lorekeeper benchmark uses, at the same commit, fetched to
the same cache directory - so a result here is comparable with a result there, and
neither harness pays to clone what the other already has.

**Why a worktree per trial rather than a shared checkout.** Both arms edit the corpus
in place; that is what the task set asks for. A worktree detached at the pinned SHA
gives each trial its own tree over one shared object database, so no trial can see
another's edits, and cleanup is a `git worktree remove` rather than a recursive delete
of a fresh clone. Trials are isolated by construction rather than by convention.

**And a clone where the `.git` must be isolated too.** A worktree isolates the *tree* and
shares the `.git`: every trial's worktree is listed in the corpus checkout's `.git/worktrees`,
and its reflog and object store are common property. `make_clone` is `git init` + `git fetch
--depth 1 <corpus> <pin>` + `git checkout --detach FETCH_HEAD` - its own `.git`, one commit,
nothing written into the corpus - and `remove_clone` is a plain delete. `make_worktree` serves
`maven.py`'s baseline; `capture_diff` measures a clone against the pin exactly as it does a
worktree.

**Why the SHA is forced after fetching.** `git clone --depth 1` lands on the branch
tip, which moves as upstream does. A measurement that drifts with upstream is not
reproducible, so the pin is asserted rather than assumed, and every scorer computes its
ground truth from that same SHA.

**And the export of what a trial wrote.** Creating a trial worktree, capturing its diff and exporting
the files the agents wrote are the three operations on one trial workspace. The export's one product
import is function-local so this module imports on its own.

**The model and the sibling's.** `Member`, `Corpus.members`, `member_checkout`
and the member fields `clone_url` / `branch` / `pinned_sha` are the vocabulary of the sibling harness's
`tests/corpus/corpora.py`, which models the same estate: the
member repositories of `github.com/mojaloop` on the same branches, members only and no root
repository. Where the two differ. The discriminator is `kind` (`mono` | `polyrepo`), not the
sibling's `branch is None` / `pinned_sha is None`: a members-only corpus here keeps `clone_url`,
`branch` and `pinned_sha` as `""`, so every `pinned_sha` reader sees a `str`. The
registry name is the lowercase `mojaloop` the CLI's `--corpus` takes, not the sibling's `Mojaloop`. A
member's clone is the nested `<cache>/mojaloop/<member>/` (`member_checkout`), not the sibling's flat
`<cache>/<member>/` beside the corpus: a flat checkout shared with the sibling would be flipped between
the two pin sets by each harness's `checkout_pinned`. And the pins are generated from the Lorekeeper
store into the pin document `mojaloop.json` under `CORPORA_DIR` rather than typed as literal rows, because arms B and X ground on the store, so the
pins must be the commits it ingested; three members therefore differ from the sibling's pins:
`documentation`, `ml-api-adapter`, `tpp-api-svc`.
`Member` carries the sibling's `languages` and `notes` with empty defaults; the store supplies neither.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.harness.corpus_overlay import (
    ROOT_POM,
    BuildOverlay,
    apply_build_overlay,
    overlay_pom_text,
)
from autonomous_agent.harness.multirepo import (
    EXCLUDE_RUN_DIRECTORIES,
    EXCLUDE_TEST_REPORTS,
    cloned_repos,
    is_run_furniture,
)

#: Where the corpus cache lives. The sibling harness reads the same variable, so a
#: machine that has run either benchmark has already paid for the clone.
CORPUS_DIR_ENV = "LOREKEEPER_CORPUS_DIR"
#: Restated from `[harness] corpus_dir` of the project file: this module imports without the
#: product package, so it cannot read the file at import; `test_project_config_harness.py` pins the
#: two equal, and `cache_dir` reads the operator's overlay when neither variable is set.
DEFAULT_CORPUS_DIR = "~/.cache/lorekeeper-corpora"

#: The corpus cache on AgentCore: the EFS path every session sees at the same
#: place. `cache_dir` reads it before `CORPUS_DIR_ENV`, which serves the docker backend
#: and the sibling harness; `corpus_root`, `ensure_corpus` and the gate's `.m2` beside the root
#: follow. An empty value is unset, as `CORPUS_DIR_ENV`'s is.
CORPUS_CACHE_ENV = "AA_CORPUS_CACHE"

#: The record a polyrepo corpus leaves at `<cache>/<name>/pins.json`: `{repo
#: name: sha}` for every pin, written last by `ensure_corpus` and only when every repository is at
#: its pin, read by `corpus_present` and compared whole against the corpus's pins - a corpus whose
#: pins moved (the store re-ingested and the pin document was regenerated) reads as
#: stale and is re-fetched repository by repository, the ones still at their pin skipped.
PINS_FILENAME = "pins.json"

#: The CLI exclude set the sibling harness restates for the same reason: `--exclude`
#: adds to these rather than replacing them, so a corpus's set has to be complete.
CLI_DEFAULT_EXCLUDES: tuple[str, ...] = (
    "node_modules",
    "venv",
    ".git",
    "dist",
    "build",
    "target",
    ".next",
)


@dataclass(frozen=True)
class Member:
    """One repository of a polyrepo corpus, at the commit the Lorekeeper store ingested.

    The sibling harness's `Member` (`tests/corpus/corpora.py`; see the module docstring): `name` is the
    clone URL's basename without `.git` - the directory the harness clones it to and the service name
    the gate and the scorers use; `clone_url` the clone URL without `.git`; `branch` the store space's
    branch (`space_id = <name>@<branch>`); `pinned_sha` the space's `last_commit_sha`; `kind` its
    `space_kind` (`code`, or `infra` for an IaC repository). `languages` and `notes` are the sibling's
    two optional fields, empty here because the store does not carry them. Generated, never typed:
    the pin document `<corpus>.json` under `CORPORA_DIR` is rendered from the store.
    """

    name: str
    clone_url: str
    branch: str
    pinned_sha: str
    kind: str
    languages: tuple[str, ...] = ()
    notes: str = ""
    #: `node`, `maven` or `none` for a member of a registered corpus, so a
    #: mixed estate is gated repository by repository; `""` = the corpus's own toolchain.
    toolchain: str = ""


@dataclass(frozen=True)
class Corpus:
    """A pinned real repository the harness measures against.

    Also a *polyrepo* corpus: `kind`, `toolchain`, `members` and `needle` carry the mono
    defaults `TRAIN_TICKET` uses.
    """

    name: str
    clone_url: str
    branch: str
    pinned_sha: str
    exclude: tuple[str, ...] = field(default=CLI_DEFAULT_EXCLUDES)
    #: Glob matching top-level directories that each become their own service.
    service_glob: str = "ts-*"
    notes: str = ""
    #: `mono` (one pinned repository, the train-ticket shape) or `polyrepo` (one `Member` per
    #: repository, read from the pin document `<name>.json` by `load_polyrepo_corpus`).
    kind: str = "mono"
    #: `maven` or `node` - decides the gate, the arms' PATH and the Developer briefs.
    toolchain: str = "maven"
    #: The members of a polyrepo corpus, sorted by name; `()` for a mono corpus.
    members: tuple[Member, ...] = ()
    #: The identifier `multirepo.isolation_report` greps for from the start clone. The default is
    #: the value of `scoring.ALLOCATION_KEY`, spelled here so this module needs no scoring import
    #: (pinned equal by `test_corpus_polyrepo.py`); a
    #: polyrepo corpus names a string present in every repository (`mojaloop`: every
    #: `package.json` names an `@mojaloop/` package) so a search reaching past the start
    #: repository counts several services.
    needle: str = "DirectTicketAllocationProportion"
    #: The derived directory name of a *registered* corpus (`registry.dir_name`:
    #: a name such as `billing-api@main` is cached under `billing-api%40main`). `""` for a built-in,
    #: whose directory is its name. Non-empty is also what marks a corpus as registered.
    dir_name: str = ""


#: The directory of the polyrepo corpora's pin documents, one `<name>.json` each; `None` until a
#: caller that ships such documents names it. A module attribute so a test can point the loader
#: and the generator at a directory of its own.
CORPORA_DIR: Path | None = None


def corpora_dir(name: str = "") -> Path:
    """`CORPORA_DIR`, or a `FileNotFoundError` when no directory of pin documents is set."""
    if CORPORA_DIR is None:
        wanted = f" {name!r}" if name else ""
        raise FileNotFoundError(f"no polyrepo corpus{wanted}: no directory of pin documents is set")
    return CORPORA_DIR


def pin_document_name(name: str) -> str:
    """How a message or a report names the pin document of polyrepo corpus `name`: its path
    relative to the checkout, its full path when it lies outside, and the bare file name when no
    directory of pin documents is set."""
    document = f"{name}.json"
    if CORPORA_DIR is None:
        return document
    path = CORPORA_DIR / document
    try:
        return path.relative_to(Path(__file__).resolve().parents[2]).as_posix()
    except ValueError:
        return str(path)


def load_polyrepo_corpus(name: str) -> Corpus:
    """The polyrepo corpus the pin document `<name>.json` under `CORPORA_DIR` describes.

    The document is rendered from the Lorekeeper store (`name`,
    `kind`, `toolchain`, `needle`, `generated_at`, `source`, `members`); the members are re-sorted by
    name here so the registry's order never depends on the file's. The mono-only fields
    (`clone_url`, `branch`, `pinned_sha`) are left `""`: nothing on the polyrepo path reads them.
    `notes` carries the document's `source` sentence. A
    missing file is a `FileNotFoundError` naming the path.
    """
    path = corpora_dir(name) / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no polyrepo corpus {name!r}: {path} does not exist")
    doc = json.loads(path.read_text(encoding="utf-8"))
    members = tuple(
        sorted(
            (
                Member(
                    name=str(row["name"]),
                    clone_url=str(row["clone_url"]),
                    branch=str(row["branch"]),
                    pinned_sha=str(row["pinned_sha"]),
                    kind=str(row["kind"]),
                )
                for row in doc["members"]
            ),
            key=lambda member: member.name,
        )
    )
    return Corpus(
        name=str(doc["name"]),
        clone_url="",
        branch="",
        pinned_sha="",
        notes=str(doc.get("source", "")),
        kind=str(doc["kind"]),
        toolchain=str(doc["toolchain"]),
        members=members,
        needle=str(doc["needle"]),
    )


def service_names_of(corpus: Corpus) -> tuple[str, ...]:
    """The members' names, in order, for a polyrepo corpus; `()` for a mono corpus, whose services
    are the `service_glob` directories of the checkout and are discovered at run time."""
    return tuple(member.name for member in corpus.members)


#: The built-in corpora by name. Empty until a caller registers one; an operator's registration
#: (`autonomous-agent add-corpus`) is read by `get_corpus` after these.
REGISTRY: dict[str, Corpus] = {}


def register_corpus(corpus: Corpus) -> Corpus:
    """Add `corpus` to the built-ins under its name and return it."""
    REGISTRY[corpus.name] = corpus
    return corpus


def corpus_from_registration(document: Mapping[str, Any]) -> Corpus:
    """The `Corpus` a registration document describes.
    A many-repository registration is a polyrepo corpus whose members
    carry their own toolchain; a `layout: mono` registration (one Maven repository of a `--space`
    source) is a mono corpus at that repository's URL, branch and pin, every top-level directory a
    service. `needle` is `""` unless the document names one: the isolation probe then runs without
    a grep."""
    # Imported here, never at module level: `autonomous_agent.harness.corpus` loads without the product.
    from autonomous_agent.corpus_registry import registry

    name = str(document["name"])
    rows = sorted(document["members"], key=lambda row: str(row["name"]))
    mono = document["layout"] == "mono"
    members = tuple(
        Member(
            name=str(row["name"]),
            clone_url=str(row["clone_url"]),
            branch=str(row["branch"]),
            pinned_sha=str(row["pinned_sha"]),
            kind=str(row["kind"]),
            toolchain=str(row["toolchain"]),
        )
        for row in rows
    )
    return Corpus(
        name=name,
        clone_url=str(rows[0]["clone_url"]) if mono else "",
        branch=str(rows[0]["branch"]) if mono else "",
        pinned_sha=str(rows[0]["pinned_sha"]) if mono else "",
        service_glob="*" if mono else "ts-*",
        notes=str(document.get("source", "")),
        kind="mono" if mono else "polyrepo",
        toolchain=str(document["toolchain"]),
        members=() if mono else members,
        needle=str(document.get("needle", "")),
        dir_name=registry.dir_name(name),
    )


def known_corpora(env: Mapping[str, str] | None = None) -> tuple[list[str], list[str]]:
    """`(built-in names, registered names)`, each sorted."""
    from autonomous_agent.corpus_registry import registry

    return sorted(REGISTRY), registry.registered_names(env)


def get_corpus(name: str | None = None, env: Mapping[str, str] | None = None) -> Corpus:
    """The corpus named exactly `name` (the configured default corpus when none is given): a built-in first, then a registration of the operator's
    registry. A registered name can never shadow a built-in. `KeyError` naming the
    built-ins, the registered names and the command that registers one; a registration that does
    not validate is a `ValueError` naming its key."""
    if name is None:
        from autonomous_agent.harness import harness_config

        name = str(harness_config.default("corpus"))
    try:
        return REGISTRY[name]
    except KeyError:
        pass
    from autonomous_agent.corpus_registry import registry

    try:
        document = registry.load(name, env)
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        registered = ", ".join(registry.registered_names(env)) or "none"
        raise KeyError(
            f"unknown corpus {name!r}; known: {known}; registered: {registered} - register one "
            "with: autonomous-agent add-corpus --hyperspace <id> | --space <space id>"
        ) from None
    return corpus_from_registration(document)


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr[-800:]}")
    return proc.stdout


def cache_dir(env: dict[str, str] | None = None) -> Path:
    e = os.environ if env is None else env
    chosen = e.get(CORPUS_CACHE_ENV) or e.get(CORPUS_DIR_ENV)
    if not chosen:
        # Imported here, never at module level: `autonomous_agent.harness.corpus` loads without the product.
        from autonomous_agent.harness import harness_config

        # The scope of the backend the environment names - `[agentcore.harness]` on the
        # shared file system, the home cache locally.
        backend = e.get("AA_AGENT_BACKEND")
        scope = backend if backend in ("docker", "agentcore") else None
        chosen = str(harness_config.value("corpus_dir", scope, e))
    return Path(chosen).expanduser()


def corpus_root(corpus: Corpus, env: dict[str, str] | None = None) -> Path:
    # A registered corpus's directory is its derived name; a built-in's is its name.
    return cache_dir(env) / (corpus.dir_name or corpus.name)


def member_checkout(corpus: Corpus, member: Member, env: dict[str, str] | None = None) -> Path:
    """Where `member` of `corpus` is checked out: `<cache>/<corpus.name>/<member.name>`, the directory
    `ensure_corpus` writes. Nested under the corpus, unlike the sibling harness's flat
    `<cache>/<member>/` - see the module docstring for why."""
    return corpus_root(corpus, env) / member.name


def ensure_corpus(corpus: Corpus, env: dict[str, str] | None = None) -> Path:
    """Return the corpus checkout, cloning and pinning it if necessary.

    Idempotent, and cheap when the corpus is already present - which it will be on any
    machine that has run the sibling benchmark or ingested the corpus into Lorekeeper.

    A polyrepo corpus is one shallow clone per member under `<root>/<member>/`
    plus `<root>/pins.json` (`_ensure_polyrepo`).
    """
    root = corpus_root(corpus, env)
    if corpus.kind == "polyrepo":
        _ensure_polyrepo(corpus, root, env)
        return root
    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--branch", corpus.branch, str(corpus.clone_url), str(root))
    return Path(checkout_pinned(root, corpus.pinned_sha)) and root


def corpus_present(corpus: Corpus, root: Path) -> bool:
    """Whether `root` holds `corpus` at its pins - the entry points' test before the preflight.

    Mono: `root/.git` exists (the pin itself
    is forced later by `checkout_pinned`). Polyrepo: `root/pins.json` exists and equals the
    corpus's `{name: sha}` - a differing, incomplete or unreadable record is *stale* (`False`), and
    `ensure_corpus` re-fetches only the repositories that moved. Never raises.
    """
    if corpus.kind != "polyrepo":
        return (root / ".git").exists()
    path = root / PINS_FILENAME
    if not path.is_file():
        return False
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    return bool(recorded == {member.name: member.pinned_sha for member in corpus.members})


#: One progress line on stderr per this many repositories of a polyrepo fetch.
_PROGRESS_EVERY = 10


def elapsed_text(seconds: float) -> str:
    """A fetch's elapsed time under the duration rule: below 60 s as whole seconds
    (`12 s`), from 60 s as `mm:ss` (`08:06`), from an hour as `h:mm:ss` (`1:02:05`)."""
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _at_pin(clone: Path, sha: str) -> bool:
    return (clone / ".git").exists() and _git("rev-parse", "HEAD", cwd=clone).strip() == sha


def _fetch_member(corpus: Corpus, member: Member, clone: Path) -> None:
    """`clone` detached at `member.pinned_sha` with one commit: `git init` (a fresh directory) +
    `remote add origin` (once), `fetch --depth 1 origin <sha>`, `checkout --detach FETCH_HEAD`, HEAD
    asserted. The same recipe `make_clone` applies against the local corpus, here against the member's
    URL. A failing step is a `RuntimeError` naming the corpus, the repository, the short sha and the
    URL, with git's stderr tail."""
    sha = member.pinned_sha
    if corpus.dir_name:
        # A registered corpus: the product's fetch - the commit id, then the member's
        # branch when the server refuses a commit id.
        from autonomous_agent.corpus_registry import probe

        try:
            probe.fetch_at_pin(clone, member.clone_url, member.branch, sha)
        except probe.GitFailure as failure:
            host = member.clone_url.split("://", 1)[-1].split("/", 1)[0]
            raise RuntimeError(
                f"corpus {corpus.name}: {member.name} could not be fetched from {host} - publish "
                f"it from a machine that can reach it: autonomous-agent publish-corpus "
                f"{corpus.name} ({failure})"
            ) from failure
        return
    try:
        if not (clone / ".git").exists():
            clone.mkdir(parents=True, exist_ok=True)
            _git("init", "-q", str(clone))
            _git("remote", "add", "origin", member.clone_url, cwd=clone)
        _git("fetch", "-q", "--depth", "1", "origin", sha, cwd=clone)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=clone)
        head = _git("rev-parse", "HEAD", cwd=clone).strip()
    except RuntimeError as exc:
        _, _, tail = str(exc).partition(" failed: ")
        raise RuntimeError(
            f"corpus {corpus.name}: {member.name} could not be fetched at {sha[:12]} from "
            f"{member.clone_url}: {(tail or str(exc)).strip()}"
        ) from exc
    if head != sha:
        raise RuntimeError(
            f"corpus {corpus.name}: {member.name} could not be fetched at {sha[:12]} from "
            f"{member.clone_url}: HEAD is {head} after the checkout"
        )


def _ensure_polyrepo(corpus: Corpus, root: Path, env: dict[str, str] | None = None) -> None:
    """Every member of `corpus` cloned shallow and detached at its sha at `member_checkout` (that is
    `root/<name>/`), a directory already at its pin skipped (one `rev-parse`, no fetch), then
    `root/pins.json` written last and only when every repository is at its pin. Progress on stderr
    every `_PROGRESS_EVERY` repositories and one closing line with the elapsed time; a stale record is
    removed before the first fetch so the directory never claims pins it does not hold.
    """
    started = time.monotonic()
    total = len(corpus.members)
    root.mkdir(parents=True, exist_ok=True)
    record = root / PINS_FILENAME
    if record.exists():
        record.unlink()
    for done, member in enumerate(corpus.members, start=1):
        clone = member_checkout(corpus, member, env)
        if not _at_pin(clone, member.pinned_sha):
            _fetch_member(corpus, member, clone)
        if done % _PROGRESS_EVERY == 0 and done < total:
            print(f"corpus {corpus.name}: {done}/{total} repositories…", file=sys.stderr)
    pins = {member.name: member.pinned_sha for member in corpus.members}
    record.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"corpus {corpus.name}: {total} repositories at their pins in "
        f"{elapsed_text(time.monotonic() - started)}",
        file=sys.stderr,
    )


def checkout_pinned(root: Path, sha: str) -> str:
    """Force `root` onto `sha`, fetching it if a shallow clone lacks it.

    Returns the resulting HEAD. Asserted rather than assumed: a clone lands on the
    branch tip, which moves, and a benchmark whose corpus drifts is not reproducible.
    """
    if _git("rev-parse", "HEAD", cwd=root).strip() == sha:
        return sha
    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=root)
    except RuntimeError:
        # Not in a shallow history - fetch just that commit.
        _git("fetch", "--depth", "1", "origin", sha, cwd=root)
    _git("checkout", "--quiet", "--force", sha, cwd=root)
    head = _git("rev-parse", "HEAD", cwd=root).strip()
    if head != sha:
        raise RuntimeError(f"corpus is not at the pin: wanted {sha}, got {head}")
    return head


# --- one tree per trial ------------------------------------------------------


#: Held around every `git worktree add` / `remove` on the one corpus checkout. The
#: arms of one run may execute concurrently (`abx_orchestrator`), and two worktree
#: operations racing on one repository is a class of failure git does not promise to survive.
#: Re-entrant because `make_worktree` removes a stale tree before adding. `make_clone`
#: holds it too: its fetch reads the same checkout a concurrent `make_worktree` or
#: `checkout_pinned` may be writing to.
WORKTREE_LOCK = threading.RLock()


def make_worktree(
    corpus_root: Path, dest: Path, sha: str, *, overlay: BuildOverlay | None = None
) -> Path:
    """A detached worktree at the pin. Removes any tree already at `dest` first.

    With `overlay` the build overlay is applied to the new tree's root pom
    before the lock is released, so a concurrent trial never sees a half-patched tree; the pin
    itself is never touched. `None` leaves the tree byte-identical to the pin.
    """
    with WORKTREE_LOCK:
        if dest.exists():
            remove_worktree(corpus_root, dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git("worktree", "add", "--detach", "--quiet", str(dest), sha, cwd=corpus_root)
        if overlay is not None:
            apply_build_overlay(dest, overlay)
    return dest


def remove_worktree(corpus_root: Path, dest: Path) -> None:
    """Best-effort teardown: git first, then the filesystem if anything survives."""
    with WORKTREE_LOCK:
        _git("worktree", "remove", "--force", str(dest), cwd=corpus_root, check=False)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)


def make_clone(
    corpus_root: Path, dest: Path, sha: str, *, overlay: BuildOverlay | None = None
) -> Path:
    """An independent, history-free checkout of the pin at `dest`.

    `git init` + `git fetch --depth 1 <corpus_root> <sha>` + `git checkout --detach FETCH_HEAD`,
    never `git worktree add`: the clone has a `.git` directory of its own holding one commit, its
    `git worktree list` names nobody but itself, and the corpus checkout gains no `.git/worktrees`
    entry - no list of sibling and prior trials, no shared reflog, no shared object store for an arm
    to read. Removes any tree already at `dest` first. The overlay, when given, is applied before
    the lock is released, as `make_worktree` does it; `None` leaves the tree byte-identical to the
    pin. Returns `dest`.

    `_diff_baseline` resolves a clone to the pin without being told it: the oldest entry in the
    clone's own HEAD reflog is the `checkout --detach`, i.e. `sha`. So `capture_diff` and
    `touched_services` score a clone exactly as they score a worktree.
    """
    with WORKTREE_LOCK:
        if dest.exists():
            remove_clone(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git("init", "-q", str(dest))
        _git("fetch", "-q", "--depth", "1", str(corpus_root), sha, cwd=dest)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
        if overlay is not None:
            apply_build_overlay(dest, overlay)
    return dest


def remove_clone(dest: Path) -> None:
    """Delete a clone. No git bookkeeping to undo - the corpus checkout never knew of it - so no
    lock and no git call; a tree already gone is a no-op."""
    shutil.rmtree(dest, ignore_errors=True)


# --- what the arm did --------------------------------------------------------

#: Files above this are excluded from a captured diff; a binary or a vendored bundle
#: tells a scorer nothing and would dominate the artifact.
_MAX_NEW_FILE_BYTES = 512 * 1024


#: git's empty tree, the same value in every repository. The last-resort diff baseline;
#: see ``_diff_baseline``. The sibling multirepo scorer holds the same constant.
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

#: The Developers' build lock at the worktree's root (skipped by `capture_diff`) -
#: the literal of `autonomous_agent.config.BUILD_LOCK_FILE`, spelled here as
#: `multirepo.py` spells it because this module must import nothing from the product package
#: (`test_corpus_imports_without_the_product_package`); `test_corpus_lock_exclusion` pins the three equal.
BUILD_LOCK_FILE = ".aa-build.lock"


def _diff_baseline(worktree: Path, baseline: str | None = None) -> str:
    """The revision the arm's work is measured against: the commit the trial started at.

    An arm may leave its work unstaged, staged, untracked or committed, and nothing in
    the preamble tells it which. ``HEAD`` reaches only the first three - it *moves with
    the commit* - so a commit baseline is the only one that reaches all four
    (``multirepo.py``'s ``repo_diff`` follows the same rule).

    **The pin is an optional argument.** ``abx_harness.py`` holds ``corpus.pinned_sha``
    and passing it is exact, so it is honoured verbatim when given. A call site that
    omits it gets a fallback derived from the worktree.

    The order is deliberate:

    1. An explicit ``baseline`` - the caller knows the pin; nothing beats it.
    2. The oldest entry in the worktree's HEAD reflog, which is the commit
       ``git worktree add --detach`` landed on, i.e. the pin. HEAD's reflog is per
       worktree, so this survives an arm that commits, commits repeatedly, or branches
       first - all of which move HEAD and none of which move this.
    3. ``@{upstream}`` then ``refs/remotes/origin/HEAD``, for a tree that is a clone
       rather than a worktree. Kept because ``capture_diff`` is a general scorer and a
       clone carries no worktree-add reflog entry.
    4. ``HEAD``. Reached only when the reflog has been expired or disabled, which loses
       committed work, and is better than raising. The root commit is not used: it
       would score a real repository's entire history as the arm's change, and a false
       corpus-sized diff is harder to notice than a missing one.
    5. The empty tree, when even ``HEAD`` does not resolve. ``git diff HEAD`` in a tree
       with no commit is an *error*, not an empty diff, and `check=False` would swallow
       the whole of that arm's work; against the empty tree every file reads as added,
       which for a tree with no commits is exactly true.
    """
    if baseline:
        return baseline
    reflog = _git("rev-list", "--walk-reflogs", "HEAD", cwd=worktree, check=False).split()
    if reflog:
        return reflog[-1]
    for ref in ("@{upstream}", "refs/remotes/origin/HEAD", "HEAD"):
        out = _git(
            "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=worktree, check=False
        )
        if out.strip():
            return out.strip()
    return _EMPTY_TREE


def _overlaid_baseline(worktree: Path, base: str, overlay: BuildOverlay) -> str | None:
    """The tree of `base` with `overlay` applied to its root pom, as a tree id in `worktree`'s own
    object store - or `None` when there is nothing to overlay (no root pom at `base`, a pom the
    overlay refuses or already satisfied, a git step that fails). Nothing in the work tree or its
    index is touched: the tree is written through a throw-away index."""

    def run(*args: str, stdin: bytes | None = None, index: str | None = None) -> bytes | None:
        env = None if index is None else {**os.environ, "GIT_INDEX_FILE": index}
        proc = subprocess.run(
            ["git", *args], cwd=worktree, input=stdin, capture_output=True, check=False, env=env
        )
        return proc.stdout if proc.returncode == 0 else None

    entry = run("ls-tree", base, "--", ROOT_POM)
    before = run("show", f"{base}:{ROOT_POM}")
    if not entry or before is None:
        return None
    try:
        after, report = overlay_pom_text(before.decode("utf-8"), overlay)
    except ValueError, UnicodeDecodeError:
        return None
    if not report.changed:
        return None
    blob = run("hash-object", "-w", "--stdin", stdin=after.encode("utf-8"))
    if blob is None:
        return None
    mode = entry.split()[0].decode("ascii")
    with tempfile.TemporaryDirectory(prefix="aa-overlay-index-") as scratch:
        index = str(Path(scratch) / "index")
        if run("read-tree", base, index=index) is None:
            return None
        cacheinfo = f"{mode},{blob.decode('ascii').strip()},{ROOT_POM}"
        if run("update-index", "--cacheinfo", cacheinfo, index=index) is None:
            return None
        tree = run("write-tree", index=index)
    return tree.decode("ascii").strip() if tree else None


def capture_diff(
    worktree: Path, baseline: str | None = None, *, overlay: BuildOverlay | None = None
) -> str:
    """Tracked changes plus the bodies of new files, as one unified-diff-shaped blob.

    Taken against ``_diff_baseline`` - the commit the trial's worktree started at - and
    not against ``HEAD``: an arm that committed its change moved HEAD with it, so
    `git diff HEAD` would be empty and the arm would score as having produced nothing. All four
    ways an arm can leave work behind are covered here: unstaged and staged and
    committed by the diff (a diff against a *commit* reads the index for what is
    tracked and the working tree for content), untracked by the synthesis below.

    Untracked files are synthesised into the diff rather than left out: an arm that
    adds a new class has changed the system, and a scorer reading only the tracked diff
    would not see it. Synthesised rather than pulled in with ``add -A -N`` so that
    ``_MAX_NEW_FILE_BYTES`` still applies - a vendored bundle would otherwise dominate
    the artifact. The two sources cannot overlap: a `??` path is by definition not in
    the index, so it is not in the diff.

    Captured before teardown (worktrees are kept by default, but a `--remove-worktrees` run
    tears down after this).

    **The synthesised sections are applicable.** Each new file is emitted as a
    real unified-diff section - `new file mode 100644`, `--- /dev/null`, `+++ b/<p>`, an
    `@@ -0,0 +1,N @@` hunk and the no-newline marker where the file lacks one - so `git apply`
    accepts the whole patch and a worktree can be rebuilt from the pin plus its patch
    (`autonomous_agent.harness.restore_worktree`). Scoring reads the `diff --git` headers and `+` lines.

    **The run's build lock is not a change.** Arm X's first `mvn` creates `.aa-build.lock`
    at the worktree's root (`BUILD_LOCK_FILE`); the root entry is skipped, as `multirepo.repo_diff`
    excludes it. Only the root one: the same name deeper in the tree is somebody's file.

    **Nor is a Node test report.** `TEST_REPORT_GLOBS` (`multirepo`'s, the literal
    of `toolchain.NODE.report_globs`) is excluded from the tracked diff and skipped as untracked, at any
    depth (a dependency's jest-junit `test/results/junit.xml` is not the arm's work).

    **One exclusion list, and the build overlay out of the arm's diff.** What is
    skipped is `multirepo.DIFF_EXCLUSIONS` - the root build lock, the run's directories (`.aa/`, a
    child's `.parity-scratch/` copy) and the test reports, tracked or untracked - the list every diff
    writer honours. With ``overlay`` - the build overlay `make_clone` applied to this tree - the diff
    is taken against the baseline **with the overlay applied** (`_overlaid_baseline`), so the overlay's
    own edit of the root pom is not reported as the arm's: a docker arm's patch then holds what an
    AgentCore session's does (the session commits the overlay before the arm starts), and applies onto
    the pin plus the overlay - what `_rebuild_agent_arm_tree` and `restore_worktree` start from.
    Without ``overlay`` the diff is taken against the plain baseline: the origin patch itself is
    cut that way.
    """
    base = _diff_baseline(worktree, baseline)
    if overlay is not None:
        base = _overlaid_baseline(worktree, base, overlay) or base
    out = [
        _git(
            "diff",
            base,
            "--",
            ".",
            *EXCLUDE_TEST_REPORTS,
            *EXCLUDE_RUN_DIRECTORIES,
            cwd=worktree,
            check=False,
        )
    ]
    for line in _git("status", "--porcelain", "-uall", cwd=worktree, check=False).splitlines():
        if not line.startswith("?? "):
            continue
        rel = line[3:].strip()
        if is_run_furniture(rel):
            continue
        path = worktree / rel
        if not path.is_file() or path.stat().st_size > _MAX_NEW_FILE_BYTES:
            continue
        try:
            body = path.read_text(errors="replace", encoding="utf-8")
        except OSError:
            continue
        out.append(new_file_section(rel, body))
    return "".join(out)


def new_file_section(rel: str, body: str) -> str:
    """One applicable unified-diff section for a file absent at the baseline.

    Shared with `autonomous_agent.harness.restore_worktree.normalise_legacy_patch`, which rewrites the legacy
    synthesised form into exactly this, so the two cannot drift. An empty file is a mode line with
    no hunk, which `git apply` creates as an empty file.
    """
    lines = body.splitlines()
    head = f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel}\n"
    if not lines:
        return head
    hunk = f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{ln}\n" for ln in lines)
    if not body.endswith("\n"):
        hunk += "\\ No newline at end of file\n"
    return head + hunk


def touched_services(
    worktree: Path, service_glob_prefix: str = "ts-", *, baseline: str | None = None
) -> list[str]:
    """Top-level service directories the arm changed, from git rather than narration.

    Same baseline as ``capture_diff`` and for the same reason: ``git status`` reports
    nothing once the arm has committed, so a service whose only change was committed
    would score as untouched in ``expect_touched`` recall.

    Two paths, because one command cannot see both: the diff against the baseline covers
    staged, unstaged and committed, and ``status`` supplies the untracked. ``--no-renames``
    keeps a file moved between two services counting as a change to both - rename
    detection would report only the destination.
    """
    touched = set()
    changed = _git(
        "diff",
        "--name-only",
        "--no-renames",
        _diff_baseline(worktree, baseline),
        cwd=worktree,
        check=False,
    ).splitlines()
    for line in _git("status", "--porcelain", "-uall", cwd=worktree, check=False).splitlines():
        if line.startswith("?? "):
            changed.append(line[3:].strip())
    for rel in changed:
        top = rel.strip().split("/", 1)[0]
        if top.startswith(service_glob_prefix):
            touched.add(top)
    return sorted(touched)


_PATCH_HEADER = re.compile(r"^diff --git a/(.*) b/(.*)$", re.MULTILINE)


def touched_services_from_patch(patch_text: str, service_glob_prefix: str = "ts-") -> list[str]:
    """`touched_services` read off a captured diff instead of the tree:
    the top-level directory of every `diff --git
    a/<p> b/<p>` header's `b/` side that starts with `service_glob_prefix`, sorted. On a diff
    `capture_diff` cut from a tree it equals `touched_services(tree, baseline=pin)` on that tree
    (pinned by `tests/harness/test_touched_services_from_patch.py`): `capture_diff` is
    `--no-renames` too, so a moved file has a header per side, and an untracked file is a header of
    its own. The harness scores an agentcore agent arm this way because the arm's tree lived on the
    arm session's local disk and only its diff came back."""
    touched = set()
    for match in _PATCH_HEADER.finditer(patch_text):
        top = match.group(2).strip().split("/", 1)[0]
        if top.startswith(service_glob_prefix):
            touched.add(top)
    return sorted(touched)


# ================================================================================================
# the developer-tree export
# ================================================================================================
# Export what a trial's agents actually wrote, as files, under one directory per repository.
#
# A benchmark trial's deliverable is code. A reviewer reading a trial afterwards wants the tree, not
# a diff of it: to open a file in an editor, to run a linter over it, to diff two trials against
# each other. The export reads the live workspace rather than parsing the captured patch.
#
# **It must be called before teardown.** ``autonomous_agent/harness/abx_harness.py`` removes the corpus worktree in a
# ``finally`` (``corpus.remove_worktree``), and a removed worktree cannot be walked or diffed. Same
# requirement as ``capture_diff``'s, for the same reason.
#
# **Two layouts, and they disagree about what a "repository" is.** It is decided from the
# filesystem rather than from a flag:
#
# * **mono** (``autonomous_agent/harness/corpus.py``): the workspace is ONE git worktree of the ``train-ticket``
#   corpus, detached at the pinned SHA. Its top-level ``ts-*`` directories are **Maven modules, not
#   repositories** - they have no ``.git`` of their own. So the repository name is the corpus name
#   (``Corpus.name``, passed as ``default_repo``) and every file keeps its full path beneath it.
# * **multirepo** (``autonomous_agent/harness/multirepo.py``): the workspace is a trial root holding many real git
#   repos - the start repo at ``<root>/<start>/`` and the agent's own clones at
#   ``<root>/scratch/<svc>/``. Each has its own ``.git``, and the trial root itself is **not** a git
#   work-tree root, so a single git call at the root reports nothing; each repository is enumerated
#   separately. The ``scratch/`` component is stripped from the exported path, because it is an
#   artifact of how the harness hands the agent a place to clone into and not part of any repository.
#
# **``workspace_present`` here is NOT ``IntegrationReport.workspace_present``.** The name means
# two unrelated things in two namespaces:
#
# * **This module's manifest key** (written in ``export_developer_tree``) answers *did the directory
#   this export was pointed at exist on the host when the harness walked it* - literally
#   ``workspace.is_dir()``, evaluated in the harness's own process at export time. ``False`` means
#   there was nothing to walk, and therefore nothing copied; it says nothing whatever about a
#   container or about a build. A plain ``bool``, because the harness always knows the answer.
# * **``autonomous_agent/contracts.py::IntegrationReport.workspace_present``** answers *was this run's
#   code visible inside the Executer's container when it tried to build* - the fact that makes a
#   ``build_ok=False`` readable rather than unfalsifiable. Three-state there (``None`` = the Executer
#   did not say), which this key deliberately is not.
#
# The two can legitimately disagree in either direction for the same trial: a workspace present on
# the host (``True`` here) is not mounted into a container the pipeline merely *attached* to
# (``False``, or unstated, there). Neither is evidence about the other. The key is in recorded
# journals under the runs directory, which keep loading under this name.
#
# **A second collision of the same shape:** ``autonomous_agent/harness/maven.py::GateResult.compiled`` (a
# two-state bool this harness computes from Maven's output) against ``IntegrationReport.compiled``
# (a three-state self-report by the model); see ``GateResult``'s docstring.
#
# Changed files come from git the way ``autonomous_agent/nodes/diff.py`` does it -
# ``git diff --name-status HEAD`` for tracked changes plus ``git ls-files --others --exclude-standard``
# for untracked ones. That combination is what catches created files while still honouring
# ``.gitignore``, so ``target/`` and ``__pycache__`` stay out without this module having to guess at
# build-output names. ``_git_inventory`` is imported rather than reimplemented, so there is one
# definition of "what did this round change", and a rename there breaks this import at collection
# time rather than during a paid run.

LOGGER = logging.getLogger(__name__)

#: Written inside ``dest``. The export is only auditable if the skips are recorded next to the
#: copies, so every path this function declined to copy is in here with the reason it declined.
MANIFEST_NAME = "manifest.json"

#: Per file. An export is a copy rather than a rendering, so this only has to stop a vendored bundle,
#: a jar or a stray binary from dominating the artifact directory - it is not a reading budget, and
#: it is 8x ``corpus._MAX_NEW_FILE_BYTES`` (512 KiB) for that reason. Read at call time so a caller
#: or a test can raise it.
MAX_FILE_BYTES = 4 * 1024 * 1024

#: The harness's own name for the directory it gives the agent to clone into
#: (``multirepo.prepare_workspace``). Never a repository, and never a path component in the export.
SCRATCH_DIR = "scratch"

#: Pruned from every walk: build output and VCS internals, none of which is developer-authored work.
#: ``.git`` and ``__pycache__`` and ``target`` are required; the rest are the same class of thing and
#: only matter in the no-git fallback, where ``.gitignore`` is not consulted because there is no git
#: to consult it.
#:
#: ``target`` has a second reason: a run that takes the created-container shape
#: (``roles/sandbox.py::sandbox_session``, ``AA_SANDBOX_IMAGE``) bind-mounts the run workspace, so a
#: containerised ``mvn`` writes into the very tree this module exports.
_EXCLUDED_DIRS = frozenset(
    {".git", "__pycache__", "target", "node_modules", ".pytest_cache", ".mypy_cache", ".venv"}
)
#: Compiled output that can sit beside its source rather than in a directory of its own.
_EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".class")

#: git's status letter for a path that no longer exists. Copying it is impossible and asking for it
#: would raise, so it is dropped before the copy loop rather than inside it.
_DELETED = "D"


def _is_repo(path: Path) -> bool:
    """A git repository root. ``.git`` is a directory in a clone and a *file* in a worktree, so this
    tests existence rather than ``is_dir``."""
    try:
        return (path / ".git").exists()
    except OSError:  # pragma: no cover - an unreadable path is simply not a repository
        return False


def _walk_for_repos(root: Path) -> dict[str, Path]:
    """Every directory under ``root`` that is a git repository, keyed by its directory name.

    Top-down, so a nested clone loses a name collision to the shallower repository holding it. The
    key is the bare directory name, which is what strips ``scratch/`` from the exported path: the
    component never becomes part of a repository's identity in the first place.
    """
    found: dict[str, Path] = {}
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in _EXCLUDED_DIRS)
        here = Path(dirpath)
        if here != root and _is_repo(here):
            found.setdefault(here.name, here)
    return found


def _discover_repos(
    workspace: Path, repo_names: Sequence[str], default_repo: str
) -> dict[str, Path]:
    """Repository name -> root on disk, for whichever layout this workspace is.

    Ordered by how much it can be trusted. A workspace that is itself a repository is the mono
    layout and has exactly one repository whatever else is under it. Otherwise every ``.git`` on disk
    is a repository, and ``multirepo.cloned_repos`` is asked as well when the caller passed the
    service list - it is the module that owns "which of these clones is a service", it normalises
    both depths, and reusing it means the two cannot drift. Passing ``workspace`` as its ``cwd`` is
    safe here precisely because we have already established it is not a repository, so it contributes
    only its ``scratch`` half.

    A discovered repository *not* in ``repo_names`` is still exported. It is developer-authored work
    that reached disk, and dropping it to make the export match a list would be a silent loss;
    the manifest records both the list and what was found so the two can be compared.
    """
    if _is_repo(workspace):
        return {default_repo or workspace.name: workspace}
    found = _walk_for_repos(workspace)
    if repo_names:
        for name, path in cloned_repos(
            workspace, workspace / SCRATCH_DIR, list(repo_names)
        ).items():
            found.setdefault(name, path)
    if not found:
        # A greenfield `runs/<id>/workspace/`: not a checkout, so every file in it is this run's
        # work and there is one implicit repository - the workspace itself.
        return {default_repo or workspace.name: workspace}
    return found


def _walk_inventory(root: Path) -> list[str]:
    """Every file under a directory that is not a checkout, as repo-relative POSIX paths."""
    paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in _EXCLUDED_DIRS)
        here = Path(dirpath)
        for name in sorted(filenames):
            if name.endswith(_EXCLUDED_SUFFIXES):
                continue
            paths.append((here / name).relative_to(root).as_posix())
    return sorted(paths)


def _repo_inventory(repo: Path) -> tuple[list[str], str]:
    # Function-local so `autonomous_agent.harness.corpus` imports without the product package; the
    # export is the one place this module needs the pipeline's own diff inventory.
    from autonomous_agent.nodes.diff import _git_inventory as git_inventory

    """(repo-relative paths that changed, how they were found).

    The mode is carried into the manifest because the two are not equally informative: ``git`` is
    "these paths differ from the commit the trial started at", and ``walk`` is "everything here",
    which is only the same statement when the directory started empty.
    """
    if _is_repo(repo):
        return [
            relative for status, relative in git_inventory(repo) if not status.startswith(_DELETED)
        ], "git"
    return _walk_inventory(repo), "walk"


def _safe_relative(relative: str) -> bool:
    """Reject anything that would land outside ``dest``.

    Defensive rather than expected: git reports repo-relative paths, but the filenames in a
    developer round were chosen by a model, and an export that can be talked into writing to `..` is
    a worse defect than a missing file.
    """
    if not relative or relative.startswith(("/", "\\")):
        return False
    parts = Path(relative).parts
    return ".." not in parts and not Path(relative).is_absolute()


def _copy_file(src: Path, dst: Path) -> str | None:
    """Copy one file's bytes. Returns None on success, else the reason it was skipped.

    Nothing propagates: this runs at the end of a paid trial, and one unreadable file must not cost
    the export of every other file. A symlink is declined rather than followed - it may point outside
    the workspace, and its target is either already in the inventory or not ours to copy.
    """
    try:
        if src.is_symlink():
            return "symlink"
        if not src.is_file():
            return "not a regular file"
        size = src.stat().st_size
        if size > MAX_FILE_BYTES:
            return f"{size} bytes, over the {MAX_FILE_BYTES}-byte cap"
        dst.parent.mkdir(parents=True, exist_ok=True)
        # `copy`, not `copy2`: `copy2` calls `copystat`, which replicates extended attributes,
        # and an S3/NFS mount rejects an xattr write with `[Errno 524]`. `copy2` writes the
        # file bytes *first* and only then fails on metadata, so the file would land on disk
        # while this function recorded it as `skipped` - an artifact tree that disagrees with
        # its own manifest.
        shutil.copy(src, dst)
    # Deliberately broad, for the reason in the docstring: the failures worth surviving here are the
    # ones nobody enumerated. `noqa` because BLE001 exempts a blind except that re-raises, and
    # re-raising is exactly what must not happen - the reason goes in the manifest instead.
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def _write_manifest(dest: Path, manifest: dict[str, Any]) -> None:
    try:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OSError, TypeError, ValueError) as exc:
        # The manifest is the audit trail, not the artifact; losing it must not lose the copies.
        LOGGER.warning("could not write %s in %s: %s", MANIFEST_NAME, dest, exc)


def export_developer_tree(
    workspace: Path,
    dest: Path,
    *,
    repo_names: Sequence[str] = (),
    default_repo: str = "",
) -> dict[str, list[str]]:
    """Copy developer-generated files into `dest/<repository-name>/<path-within-that-repo>`.

    Returns {repository name: sorted list of repo-relative paths copied}.

    ``dest`` is the ``developer/`` directory itself, created if it does not exist, and a
    ``manifest.json`` is written inside it recording per repository what was copied and what was
    skipped with the reason.

    **Call this while the tree still exists** - before ``corpus.remove_worktree`` in the caller's
    ``finally``. It reads the live workspace, not a captured patch.

    "Developer-generated" is an attribution this function cannot verify and does not check: it
    exports *what changed in this workspace*, whoever wrote it. Where the run workspace is mounted
    into a build container, a file the build wrote is indistinguishable on disk
    from one the Developer wrote. ``_EXCLUDED_DIRS`` keeps the obvious build output out; nothing here
    can tell the two authors apart, and a reader auditing authorship should read the trace, not this.

    A repository appears in the returned mapping only when at least one file was copied for it, so a
    missing, empty or entirely-skipped workspace returns ``{}``. The manifest still lists it; the
    return value is what the caller reports as exported. Nothing here raises: it runs at the end of a
    paid trial, where a failed export must cost the archive and not the trial.
    """
    copied: dict[str, list[str]] = {}
    manifest: dict[str, Any] = {
        "workspace": str(workspace),
        "dest": str(dest),
        "generated_at": datetime.now(UTC).isoformat(),
        # "was there a directory here on the host to walk", and nothing more - set True below once
        # `workspace.is_dir()` has actually said so, and left False on every path that returns
        # early. **Not** `contracts.IntegrationReport.workspace_present`
        # (`autonomous_agent/contracts.py`), which is about whether the Executer's *container* could
        # see this run's code; same spelling, different question, different namespace. The
        # export section's opening comment has the full distinction.
        "workspace_present": False,
        "repo_names": list(repo_names),
        "default_repo": default_repo,
        "max_file_bytes": MAX_FILE_BYTES,
        "repositories": {},
        "totals": {"repositories": 0, "copied": 0, "skipped": 0},
    }
    try:
        if not workspace.is_dir():
            LOGGER.warning("nothing to export: workspace %s does not exist", workspace)
            _write_manifest(dest, manifest)
            return {}
        manifest["workspace_present"] = True
        repos = _discover_repos(workspace, repo_names, default_repo)
        skipped_total = 0
        for name, root in sorted(repos.items()):
            inventory, mode = _repo_inventory(root)
            entry: dict[str, Any] = {
                "root": str(root),
                "mode": mode,
                "copied": [],
                "skipped": [],
            }
            for relative in inventory:
                if not _safe_relative(relative):
                    entry["skipped"].append({"path": relative, "reason": "unsafe path"})
                    continue
                reason = _copy_file(root / relative, dest / name / relative)
                if reason is None:
                    entry["copied"].append(relative)
                else:
                    entry["skipped"].append({"path": relative, "reason": reason})
                    LOGGER.warning("not exported: %s/%s (%s)", name, relative, reason)
            entry["copied"].sort()
            entry["skipped"].sort(key=lambda item: str(item["path"]))
            skipped_total += len(entry["skipped"])
            manifest["repositories"][name] = entry
            if entry["copied"]:
                copied[name] = list(entry["copied"])
        manifest["totals"] = {
            "repositories": len(repos),
            "copied": sum(len(paths) for paths in copied.values()),
            "skipped": skipped_total,
        }
    # Same reason as `_copy_file`, one level up: a layout this function did not anticipate should
    # produce a manifest saying so, not an exception out of a `finally` in the harness.
    except Exception as exc:  # noqa: BLE001
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        LOGGER.warning("developer-tree export failed for %s: %s", workspace, manifest["error"])
    _write_manifest(dest, manifest)
    return copied
