"""The shared file system, spelled once.

One EFS file system, three mount points: `EFS_ROOT` (`aa-shared`, read-write on every runtime) with
the five `LAYOUT` directories, `CONFIG_ROOT` (the type's `aa-config-<type>`, read-only) and
`CONFIG_ADMIN_ROOT` (`aa-config-admin`, the orchestrator's writable view of every type's directory).
A run directory under `runs/` has exactly `ledger.new_run`'s shape - `agents/<id>/`, `workspace/`,
`shared/`, `trace.jsonl`, `ledger.json` - plus `launches.jsonl` where the docker backend writes
`containers.jsonl` (`RunPaths`, `run_paths`); an invocation's state lives under `invocations/<id>/`
(`invocation_dir`). `under` is the check the agent server runs on every path an invocation hands
it, and `config_digest` is what `publish_config` answers after writing a type's configuration
directory.

The Maven snapshot for AgentCore sessions lives under the `m2` directory: `<root>/m2/snapshot-<digest>/` holds the operator's
snapshot in `arm_cache`'s shape (`m2/repository`, optional `npm/`, `go/`) plus `digest.txt`, and
`<root>/m2/current` is a symlink to the snapshot in use (`snapshot_dir`, `current_snapshot`,
`incoming_dir` for the chunks `publish_m2_chunk` receives). The digest is `arm_cache.describe_baseline`'s
(sha256 over the `m2/repository` manifest), computed by the harness side, never here.

Standard library only, Python 3.12 syntax only: the arm image's `arm_server` runs on the image's
`/usr/bin/python3.12` and may import this module beside `constants`.
Nothing here touches AWS and nothing here mounts anything: these are paths and the rules about them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from extensions.agentcore import constants
from extensions.agentcore.constants import LAUNCHES_FILE

#: Where the `aa-shared` access point (root `/aa`) is mounted, read-write, on every runtime.
EFS_ROOT = constants.EFS_ROOT
#: Where a type's `aa-config-<type>` access point is mounted, read-only, on that type's runtime only.
CONFIG_ROOT = constants.CONFIG_ROOT
#: Where the `aa-config-admin` access point (root `/aa-config`) is mounted, read-write, on the
#: orchestrator only - the one writer of the configuration directories.
CONFIG_ADMIN_ROOT = constants.CONFIG_ADMIN_ROOT
#: The five top-level directories under `EFS_ROOT`.
LAYOUT: tuple[str, ...] = ("runs", "invocations", "corpora", "m2", "reports")
#: The one directory `under` admits paths from: the only place an agent is ever asked to write.
RUNS_DIR = "runs"
INVOCATIONS_DIR = "invocations"
#: The corpus cache on the shared file system: `corpus.CORPUS_CACHE_ENV` names
#: `corpus_cache(EFS_ROOT)` in the orchestrator's process, so the in-process harness clones and reads
#: the corpus here and never under the session's home.
CORPORA_DIR = "corpora"
#: The Maven snapshot's place: under
#: `<root>/m2`, one `snapshot-<digest>/` per published snapshot, `current` -> the one in use, each
#: snapshot carrying its own `digest.txt`; `incoming-<digest>/` holds the chunks of a publish in flight.
M2_DIR = "m2"
SNAPSHOT_PREFIX = "snapshot-"
INCOMING_PREFIX = "incoming-"
CURRENT_SNAPSHOT = "current"
DIGEST_FILE = "digest.txt"
#: What makes a directory a snapshot: `arm_cache.MANIFEST_ROOT`, spelled here (standard library only).
SNAPSHOT_REPOSITORY: tuple[str, ...] = ("m2", "repository")


def corpus_cache(root: str | Path = EFS_ROOT) -> Path:
    """`<root>/corpora` - the value of `AA_CORPUS_CACHE` on the orchestrator."""
    return Path(root) / CORPORA_DIR


def snapshot_dir(root: str | Path, digest: str) -> Path:
    """`<root>/m2/snapshot-<digest>`; nothing is created. A digest that is not one path segment is
    refused (`ValueError`), so no payload can name a directory outside `m2/`."""
    return Path(root) / M2_DIR / f"{SNAPSHOT_PREFIX}{_segment(digest, 'digest')}"


def incoming_dir(root: str | Path, digest: str) -> Path:
    """`<root>/m2/incoming-<digest>` - where `publish_m2_chunk` writes the parts; nothing is created."""
    return Path(root) / M2_DIR / f"{INCOMING_PREFIX}{_segment(digest, 'digest')}"


def current_snapshot(root: str | Path = EFS_ROOT) -> Path | None:
    """The snapshot `<root>/m2/current` names, resolved, when it is a directory holding
    `m2/repository`; `None` for no link, a dangling link or a directory without a repository.

    The one question the orchestrator asks before it names `AA_ARM_CACHE_BASELINE` and the
    preflight asks before it reads `digest.txt`: "is there a Maven snapshot to build from?"
    """
    link = Path(root) / M2_DIR / CURRENT_SNAPSHOT
    if not link.is_dir():  # follows the link; False for a dangling one
        return None
    target = link.resolve()
    if not target.joinpath(*SNAPSHOT_REPOSITORY).is_dir():
        return None
    return target


@dataclass(frozen=True)
class RunPaths:
    """One run's directory on the shared file system, in `ledger.new_run`'s shape."""

    run_dir: Path
    agents: Path
    workspace: Path
    shared: Path
    trace: Path
    ledger: Path
    launches: Path


def _segment(identifier: str, what: str) -> str:
    """`identifier` as a single path segment; anything that could leave its directory is refused."""
    if (
        not identifier
        or identifier in {".", ".."}
        or "/" in identifier
        or "\\" in identifier
        or "\0" in identifier
    ):
        raise ValueError(f"{what} must be one path segment, got {identifier!r}")
    return identifier


def run_paths(run_id: str, root: str | Path = EFS_ROOT) -> RunPaths:
    """The paths of run `run_id` under `root`; nothing is created (`ledger.new_run` does that)."""
    run_dir = Path(root) / RUNS_DIR / _segment(run_id, "run_id")
    return RunPaths(
        run_dir=run_dir,
        agents=run_dir / "agents",
        workspace=run_dir / "workspace",
        shared=run_dir / "shared",
        trace=run_dir / "trace.jsonl",
        ledger=run_dir / "ledger.json",
        launches=run_dir / LAUNCHES_FILE,
    )


def invocation_dir(invocation_id: str, root: str | Path = EFS_ROOT) -> Path:
    """`<root>/invocations/<invocation_id>`; nothing is created."""
    return Path(root) / INVOCATIONS_DIR / _segment(invocation_id, "invocation_id")


def ensure_layout(root: str | Path = EFS_ROOT) -> Path:
    """Create the five `LAYOUT` directories under `root` (idempotent); returns `root` as a Path."""
    base = Path(root)
    for name in LAYOUT:
        (base / name).mkdir(parents=True, exist_ok=True)
    return base


def placeholder_path(path: str | Path) -> Path:
    """`path` as written, provided it is absolute and spells no `..` segment; `ValueError` otherwise.

    The two syntactic checks of `under`, on their own, for a path the server never opens: a
    local-first launch's `cwd` is the harness's placeholder (`<work root>/<run>/wt-<arm>-<trial>/…`
    on the multirepo layout), substituted textually for the materialised tree and re-based by
    `_child_cwd` - so it is not resolved (a resolution could rewrite what the substitution must
    match) and not contained (the placeholder is not under `runs/`).
    """
    candidate = Path(path)
    if not candidate.is_absolute():
        raise ValueError(f"{candidate} is not absolute; every path on the shared mount is")
    if ".." in candidate.parts:
        raise ValueError(f"{candidate} spells a '..' segment")
    return candidate


def under(root: str | Path, path: str | Path) -> Path:
    """`path` resolved, provided it is strictly under `<root>/runs/`; `ValueError` otherwise.

    The check the agent server runs on every path an invocation hands it. `path` must be
    absolute (a relative one would be resolved against the session's cwd, which is nobody's intent),
    may not spell a `..` segment (refused as written, even one that would resolve back inside), and is
    followed through symlinks before the containment test, so a link under `runs/` pointing out is
    refused on its target. The `runs` directory itself is not under `runs/`: no launch argument is
    ever the runs root, and admitting it would let an agent write `output.json` into it.
    """
    candidate = placeholder_path(path)
    runs_root = (Path(root) / RUNS_DIR).resolve()
    resolved = candidate.resolve()
    if resolved == runs_root or not resolved.is_relative_to(runs_root):
        raise ValueError(f"{candidate} (resolved {resolved}) is not under {runs_root}")
    return resolved


def config_digest(directory: str | Path) -> str:
    """A sha256 over the files of `directory`: sorted relative paths and their bytes, nothing else.

    Each file contributes its POSIX relative path, a NUL, its length as eight big-endian bytes and
    its bytes, so neither a rename nor a boundary shift between two files can collide. Modes and
    times are not hashed: the digest says what the configuration *is*, which is what
    `publish_config` answers and what a preflight compares. A missing directory raises rather
    than quietly digesting as empty.
    """
    base = Path(directory)
    if not base.is_dir():
        raise FileNotFoundError(f"{base} is not a directory")
    hasher = hashlib.sha256()
    files = sorted((p.relative_to(base).as_posix(), p) for p in base.rglob("*") if p.is_file())
    for relative, path in files:
        data = path.read_bytes()
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(len(data).to_bytes(8, "big"))
        hasher.update(data)
    return hasher.hexdigest()
