"""Where the Node gate works: the session's local disk when it has room, else the run directory.

On AgentCore the run directory lives on the shared EFS, and a Node tree is tens of thousands of small
files: an install, a test run or a removal of such a tree is one NFS round trip per file there, many
times slower than on local disk. The gate's trees are the harness's own, so they move:
`choose_gate_scratch` measures
candidate directories at run time (`AA_GATE_SCRATCH` when set, else `~/.cache/aa-gate-scratch`, then
`/tmp/aa-gate-scratch`) and returns the first with at least `GATE_SCRATCH_MIN_FREE_BYTES` free, or the
run directory with the reason. The baseline *results* stay under `runs/_baselines` on the shared file
system, where every arm's gate reads them. Under the docker backend the run directory is local disk
already and the answer is always the run directory.

Standard library only; `shutil.disk_usage` and `/proc/mounts` are injectable so the choice is tested
without a disk of the measured size.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from autonomous_agent.harness import harness_config

#: The operator's override: a directory to use, or `efs` for the run directory in so many words.
GATE_SCRATCH_ENV = "AA_GATE_SCRATCH"
#: The word that asks for the run directory.
GATE_SCRATCH_EFS = "efs"
#: Room a gate needs: a node-rdkafka repository's `node_modules` is ~1 GB, a gate copy and a baseline
#: clone may be installed one after the other, and the installs leave temporary files - 4 GiB covers
#: two such trees with margin.
GATE_SCRATCH_MIN_FREE_BYTES: int = harness_config.default(
    "gate_scratch_min_free_bytes", "agentcore"
)
#: `GateScratch.source`: the gate works on local disk, or in the run directory.
SOURCE_LOCAL = "local"
SOURCE_RUN_DIR = "run_dir"
#: The directory name under each default root.
SCRATCH_NAME = "aa-gate-scratch"
#: The backend whose run directory is on the shared file system.
AGENTCORE_BACKEND = "agentcore"

_GIB = 1024**3


@dataclass(frozen=True)
class GateScratch:
    """What was chosen and why: `path` (the directory the gate works under), `source`
    (`SOURCE_LOCAL` | `SOURCE_RUN_DIR`), the mount's `fstype`, the measured `free_bytes`/`total_bytes`
    of that path, and `reason` (empty for a local choice without a skipped candidate; otherwise why
    each skipped candidate was skipped, or why the run directory was taken)."""

    path: Path
    source: str
    fstype: str
    free_bytes: int
    total_bytes: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready: `path` as text, the rest as they are (`run-meta.json` → `gate_scratch`)."""
        document = asdict(self)
        document["path"] = str(self.path)
        return document

    def line(self) -> str:
        """The pre-spend stderr line."""
        if self.source == SOURCE_LOCAL:
            return (
                f"gate scratch: {self.path} ({self.fstype}, {_gib(self.free_bytes)} GiB free, "
                f"{SOURCE_LOCAL})"
            )
        return f"gate scratch: run directory — {self.reason}"


def _gib(count: int) -> str:
    return f"{count / _GIB:.1f}"


def default_candidates(env: Mapping[str, str]) -> list[Path]:
    """`AA_GATE_SCRATCH` alone when it names a directory; else the user's cache then `/tmp`."""
    named = (env.get(GATE_SCRATCH_ENV) or "").strip()
    if named and named != GATE_SCRATCH_EFS:
        return [Path(named).expanduser()]
    roots = harness_config.value("gate_scratch_roots", "agentcore", env)
    return [Path(root).expanduser() for root in roots]


def fstype_of(path: str | os.PathLike[str], *, mounts_text: str | None = None) -> str:
    """The filesystem type of the mount holding `path` - the longest mount point that prefixes the
    path's real location in `/proc/mounts` (or `mounts_text`); `unknown` when none does or the table
    cannot be read."""
    if mounts_text is None:
        try:
            mounts_text = Path("/proc/mounts").read_text(encoding="utf-8")
        except OSError:
            return "unknown"
    real = os.path.realpath(str(path))
    best: tuple[int, str] | None = None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        point, fstype = parts[1].replace("\\040", " "), parts[2]
        under = real == point or real.startswith(point.rstrip("/") + "/")
        if under and (best is None or len(point) > best[0]):
            best = (len(point), fstype)
    return best[1] if best is not None else "unknown"


def _probe(
    candidate: Path, disk_usage: Callable[[str | os.PathLike[str]], Any]
) -> tuple[Any | None, str]:
    """Create `candidate`, measure its disk; `(usage, "")` or `(None, <why not>)`."""
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        marker = candidate / ".aa-gate-scratch-probe"
        marker.write_text("probe\n", encoding="utf-8")
        marker.unlink()
    except OSError as exc:
        return None, f"{candidate}: not writable ({type(exc).__name__}: {exc})"
    try:
        return disk_usage(candidate), ""
    except OSError as exc:
        return None, f"{candidate}: no disk figures ({type(exc).__name__}: {exc})"


def _measure(path: Path, disk_usage: Callable[[str | os.PathLike[str]], Any]) -> tuple[int, int]:
    try:
        usage = disk_usage(path)
        return int(usage.free), int(usage.total)
    except OSError:
        return 0, 0


def choose_gate_scratch(
    run_dir: Path,
    env: Mapping[str, str],
    *,
    backend: str | None,
    candidates: Sequence[Path] | None = None,
    disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
    mounts_text: str | None = None,
    min_free_bytes: int = GATE_SCRATCH_MIN_FREE_BYTES,
) -> GateScratch:
    """The gate's working directory for this run (see the module docstring).

    `backend` other than `agentcore` → the run directory (`docker backend: the run directory is local
    disk`), nothing created. `AA_GATE_SCRATCH=efs` → the run directory, said so. Otherwise the first of
    `candidates` (default `default_candidates(env)`) that can be created, written and has
    `min_free_bytes` free; every skipped candidate's reason is kept, and when none fits the run
    directory is taken with all of them.
    """
    run_dir = Path(run_dir)

    def run_dir_choice(reason: str) -> GateScratch:
        free, total = _measure(run_dir, disk_usage)
        return GateScratch(
            path=run_dir,
            source=SOURCE_RUN_DIR,
            fstype=fstype_of(run_dir, mounts_text=mounts_text),
            free_bytes=free,
            total_bytes=total,
            reason=reason,
        )

    if backend != AGENTCORE_BACKEND:
        return run_dir_choice(f"{backend or 'docker'} backend: the run directory is local disk")
    if (env.get(GATE_SCRATCH_ENV) or "").strip() == GATE_SCRATCH_EFS:
        return run_dir_choice(
            f"{GATE_SCRATCH_ENV}={GATE_SCRATCH_EFS}: the run directory was asked for"
        )
    skipped: list[str] = []
    for candidate in [
        Path(c) for c in (candidates if candidates is not None else default_candidates(env))
    ]:
        usage, why = _probe(candidate, disk_usage)
        if usage is None:
            skipped.append(why)
            continue
        free, total = int(usage.free), int(usage.total)
        if free < min_free_bytes:
            skipped.append(
                f"{candidate}: {_gib(free)} GiB free, under the {_gib(min_free_bytes)} GiB a gate needs"
            )
            continue
        return GateScratch(
            path=candidate,
            source=SOURCE_LOCAL,
            fstype=fstype_of(candidate, mounts_text=mounts_text),
            free_bytes=free,
            total_bytes=total,
            reason="; ".join(skipped),
        )
    return run_dir_choice(
        "no local directory with room - " + "; ".join(skipped)
        if skipped
        else "no candidate directory"
    )
