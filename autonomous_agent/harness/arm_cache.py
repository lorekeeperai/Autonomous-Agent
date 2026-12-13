"""Per-trial dependency caches for the contained arms.

**Why a copy per trial.** A trial's container mounts the
trial's own directories and nothing else, so a warm Maven, npm or Go cache cannot be the operator's
`~/.m2` - that is a host path outside the run, shared across trials and arms, and mounting it is the
very reach the container exists to make impossible. Instead `AA_ARM_CACHE_BASELINE` names a read-only
snapshot the operator maintains - `m2/` in the shape of a whole `~/.m2` (a `repository/` inside),
`npm/` a whole `~/.npm`, `go/` a whole `$GOPATH/pkg/mod` - and the harness copies it into
`<run>/cache-<arm>-<n>/` before the trial and mounts the copy under `/home/agent`. Unset means three
empty directories and Maven online; the deviation says so. The snapshot is the operator's to
produce, so a named directory that is absent is a `ValueError` naming the variable, not a quiet
empty cache: a trial that looks warm and is not would be measured as if it were.

**Why Maven goes offline when `m2/` was seeded.** A seeded repository is the whole point of the
baseline - the build resolves from the copy and the network is never asked - and `<offline>true</offline>`
in the user `settings.xml` is what makes an unresolvable artifact fail loudly instead of downloading
into the per-trial copy behind the measurement. A `settings.xml` the baseline already carries is kept
verbatim: the operator's mirrors and proxies are theirs to set. npm and Go get no offline flag;
their copies simply make the usual paths warm.

Nothing here reads the process environment or the operator's home; the baseline and the destination
are parameters, and `baseline_dir` is the one reader of the variable, given the mapping to read.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.harness import harness_config
from autonomous_agent.harness.arm_container import CONTAINER_HOME

#: The operator's read-only snapshot directory; empty counts as unset (the repository's convention).
ARM_CACHE_BASELINE_ENV = "AA_ARM_CACHE_BASELINE"
#: The three cache kinds, each a subdirectory of the baseline and of the per-trial copy.
CACHE_KINDS: tuple[str, ...] = tuple(harness_config.default("container.cache_kinds"))

#: Container-side targets: the tools' own default cache locations under the image's `HOME`.
CONTAINER_M2 = f"{CONTAINER_HOME}/.m2"
CONTAINER_NPM = f"{CONTAINER_HOME}/.npm"
CONTAINER_GO_MOD = f"{CONTAINER_HOME}/go/pkg/mod"

MAVEN_SETTINGS_NAME = "settings.xml"
MAVEN_OFFLINE_SETTINGS = """\
<?xml version="1.0" encoding="UTF-8"?>
<!-- Written by autonomous_agent/harness/arm_cache.py: this m2/ was seeded from AA_ARM_CACHE_BASELINE, so Maven
     resolves from the copy and never reaches the network. -->
<settings xmlns="http://maven.apache.org/SETTINGS/1.2.0"
          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
          xsi:schemaLocation="http://maven.apache.org/SETTINGS/1.2.0
                              https://maven.apache.org/xsd/settings-1.2.0.xsd">
  <offline>true</offline>
</settings>
"""


@dataclass(frozen=True)
class TrialCache:
    """The trial's three cache directories on the host, and whether a baseline filled them.

    `seeded` is true when a baseline directory was given (and so copied); Maven is offline iff the
    baseline held an `m2/`, which is what wrote `settings.xml` into `m2`.
    """

    m2: Path
    npm: Path
    go: Path
    seeded: bool


def baseline_dir(env: Mapping[str, str]) -> Path | None:
    """`AA_ARM_CACHE_BASELINE` as a directory - else `[harness] arm_cache_baseline` of the project
    file under the operator's overlay - or `None` when neither names one.

    A value naming something that is not a directory is a `ValueError` that names the variable: the
    misconfiguration is refused before a trial is paid for, not discovered as a cold build inside it.
    """
    raw = env.get(ARM_CACHE_BASELINE_ENV) or str(
        harness_config.value("arm_cache_baseline", None, env) or ""
    )
    if not raw:
        return None
    return _existing_baseline(Path(raw))


def _existing_baseline(baseline: Path) -> Path:
    if not baseline.is_dir():
        raise ValueError(
            f"{ARM_CACHE_BASELINE_ENV} names {str(baseline)!r}, which is not a directory; point it "
            f"at a snapshot holding {'/, '.join(CACHE_KINDS)}/, or unset it for empty per-trial caches"
        )
    return baseline


def seed_trial_cache(
    baseline: Path | None, dest: Path, *, m2_overrides: Mapping[str, str] | None = None
) -> TrialCache:
    """Create `dest/{m2,npm,go}`, copy each kind the baseline holds into it, set Maven offline.

    `dest` is the trial's own directory (`<run>/cache-<arm>-<n>/`); seeding it twice is idempotent
    (`dirs_exist_ok`). Only the kinds present in the baseline are copied, so a baseline without a
    `go/` leaves `go` empty and a baseline without an `m2/` leaves Maven online. A `settings.xml` the
    baseline carries survives the copy untouched.

    The copy is the trial's, so it is made owner-writable after the copy:
    `shutil.copytree` preserves the snapshot's modes, and the snapshot is read-only by design, so
    without this `settings.xml` could not be written into a `dr-xr-xr-x` copy. The snapshot itself
    is read from only.
    """
    if baseline is not None:
        baseline = _existing_baseline(baseline)
    dirs = {kind: dest / kind for kind in CACHE_KINDS}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    if baseline is not None:
        for kind, path in dirs.items():
            source = baseline / kind
            if source.is_dir():
                shutil.copytree(source, path, dirs_exist_ok=True)
                _make_owner_writable(path)
        settings = dirs["m2"] / MAVEN_SETTINGS_NAME
        if (baseline / "m2").is_dir() and not settings.exists():
            settings.write_text(MAVEN_OFFLINE_SETTINGS, encoding="utf-8")
    # Files the trial's Maven cache must hold in place of the snapshot's - written
    # after the copy (a re-seed copies the snapshot's back first), each a fresh file so a copy that
    # shares blocks with the snapshot never writes through to it.
    for rel, text in (m2_overrides or {}).items():
        target = dirs["m2"] / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.write_text(text, encoding="utf-8")
    return TrialCache(m2=dirs["m2"], npm=dirs["npm"], go=dirs["go"], seeded=baseline is not None)


def _make_owner_writable(root: Path) -> None:
    """Give the trial's copy back to its owner: `u+w` on every file, `u+rwx` on every directory.

    Every other bit is left as the snapshot had it - a Go cache's executable scripts stay executable,
    group and others still cannot write. Directories are visited top-down so a read-only directory is
    opened before its children are reached; symlinks are not followed and not chmod'ed.
    """
    for dirpath, _dirnames, filenames in os.walk(root):
        directory = Path(dirpath)
        directory.chmod(directory.stat().st_mode | stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        for name in filenames:
            file = directory / name
            if not file.is_symlink():
                file.chmod(file.stat().st_mode | stat.S_IRUSR | stat.S_IWUSR)


def cache_mounts(cache: TrialCache) -> list[tuple[Path, str]]:
    """`(host, container)` pairs for `ArmMounts.caches`: the copies at the tools' default paths."""
    return [(cache.m2, CONTAINER_M2), (cache.npm, CONTAINER_NPM), (cache.go, CONTAINER_GO_MOD)]


# --- Cache baseline recorded ---------------------------------------------------------------------------
# A run says which snapshot seeded its arms. `describe_baseline` is taken **once per run**, before the
# first trial's copy, and travels three ways: into run-meta (`arm_cache_baseline`), onto every journal
# row as `cache_baseline_digest` (read back from the run's meta, never recomputed per trial), and into
# the deviation sentence's Maven clause. The digest is over the `m2/repository` manifest - relative
# paths and sizes, never contents: a re-seed changes sizes and paths, a 3 GB tree hashed by content on
# every launch would cost more than the copy it describes, and a path alone says nothing when the
# directory is re-seeded in place. A seeded snapshot changes what the arms' Maven does (offline from
# the copy rather than online), so runs with and without one do not compare; the record says which.

#: The Maven clause of `abx_harness.CONTAINED_ARMS_DEVIATION`, the one
#: `contained_arms_deviation` replaces with `cache_baseline_deviation`'s reading.
MAVEN_CLAUSE_TEMPLATE = "Maven runs offline when `AA_ARM_CACHE_BASELINE` is seeded"
#: The manifest's root inside the snapshot: what Maven resolves from, so what the digest is over.
MANIFEST_ROOT = ("m2", "repository")
#: How many hex characters of the digest a reader sees (`BaselineRecord.short`).
SHORT_DIGEST = 12
#: The run-meta key, and the string it holds when no snapshot was seeded.
ARM_CACHE_BASELINE_KEY = "arm_cache_baseline"
ARM_CACHE_BASELINE_UNSET = "unset"


@dataclass(frozen=True)
class KindRecord:
    """One cache kind's size in the snapshot: files, bytes, and the newest file's mtime (`None` for
    a kind the snapshot lacks or holds empty)."""

    files: int
    bytes: int
    newest_mtime: float | None

    def as_dict(self) -> dict[str, Any]:
        return {"files": self.files, "bytes": self.bytes, "newest_mtime": self.newest_mtime}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> KindRecord:
        newest = payload.get("newest_mtime")
        return cls(
            files=int(payload.get("files") or 0),
            bytes=int(payload.get("bytes") or 0),
            newest_mtime=float(newest) if newest is not None else None,
        )


@dataclass(frozen=True)
class BaselineRecord:
    """What a run read about its snapshot, once, before the first trial copied it.

    `digest` is sha256 over the sorted `<relative posix path>\t<size>` lines of `m2/repository`;
    `digest_files` is that manifest's line count (0, and the empty manifest's digest, when the
    snapshot has no repository); `maven_offline` is `seed_trial_cache`'s rule - the snapshot holds an
    `m2/` - so the deviation says what Maven did rather than what it would do; `newest_mtime` is the
    newest file over every kind. Frozen and pure: nothing here re-reads the snapshot.
    """

    path: str
    kinds: dict[str, KindRecord]
    digest: str
    digest_files: int
    maven_offline: bool
    newest_mtime: float | None

    @property
    def short(self) -> str:
        """The digest a reader sees: its first `SHORT_DIGEST` hex characters."""
        return self.digest[:SHORT_DIGEST]

    @property
    def m2_bytes(self) -> int:
        return self.kinds["m2"].bytes if "m2" in self.kinds else 0

    def as_dict(self) -> dict[str, Any]:
        """The run-meta payload (`arm_cache_baseline`)."""
        return {
            "path": self.path,
            "kinds": {kind: record.as_dict() for kind, record in self.kinds.items()},
            "digest": self.digest,
            "digest_files": self.digest_files,
            "maven_offline": self.maven_offline,
            "newest_mtime": self.newest_mtime,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BaselineRecord:
        kinds = payload.get("kinds") or {}
        newest = payload.get("newest_mtime")
        return cls(
            path=str(payload.get("path") or ""),
            kinds={str(k): KindRecord.from_dict(v or {}) for k, v in dict(kinds).items()},
            digest=str(payload.get("digest") or ""),
            digest_files=int(payload.get("digest_files") or 0),
            maven_offline=bool(payload.get("maven_offline")),
            newest_mtime=float(newest) if newest is not None else None,
        )


def _describe_kind(root: Path) -> KindRecord:
    """Files, bytes and newest mtime under `root`; the zero record when it is not a directory."""
    if not root.is_dir():
        return KindRecord(files=0, bytes=0, newest_mtime=None)
    files = 0
    total = 0
    newest: float | None = None
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        stat = path.stat()
        files += 1
        total += stat.st_size
        newest = stat.st_mtime if newest is None else max(newest, stat.st_mtime)
    return KindRecord(files=files, bytes=total, newest_mtime=newest)


def _manifest_digest(repository: Path) -> tuple[str, int]:
    """sha256 over the sorted `<relative posix path>\t<size>` lines of `repository`, and the line
    count. An absent repository is the empty manifest - a value two such snapshots share."""
    lines: list[str] = []
    if repository.is_dir():
        for path in repository.rglob("*"):
            if path.is_file():
                lines.append(f"{path.relative_to(repository).as_posix()}\t{path.stat().st_size}")
    lines.sort()
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(), len(lines)


def describe_baseline(baseline: Path | None) -> BaselineRecord | None:
    """The snapshot's record, or `None` when no snapshot is named.

    A named directory that is absent is the same `ValueError` `baseline_dir` raises (`_existing_baseline`):
    the misconfiguration is refused before a trial is paid for. Paths and sizes only - one directory
    walk, no content read - so the description is cheap enough to take on every launch.
    """
    if baseline is None:
        return None
    baseline = _existing_baseline(baseline)
    kinds = {kind: _describe_kind(baseline / kind) for kind in CACHE_KINDS}
    digest, digest_files = _manifest_digest(baseline.joinpath(*MANIFEST_ROOT))
    newest = [record.newest_mtime for record in kinds.values() if record.newest_mtime is not None]
    return BaselineRecord(
        path=str(baseline),
        kinds=kinds,
        digest=digest,
        digest_files=digest_files,
        maven_offline=(baseline / "m2").is_dir(),
        newest_mtime=max(newest) if newest else None,
    )


def cache_baseline_deviation(record: BaselineRecord | None) -> str:
    """The Maven clause of the contained-arms deviation, as a reading rather than a rule:
    `Maven ran offline from snapshot <short> (<m2 bytes> bytes, newest file <YYYY-MM-DD>)` when a
    snapshot with an `m2/` was seeded, `Maven ran online: no snapshot was seeded` when none was, and
    `Maven ran online: snapshot <short> holds no m2/` for a snapshot without one."""
    if record is None:
        return "Maven ran online: no snapshot was seeded"
    if not record.maven_offline:
        return f"Maven ran online: snapshot {record.short} holds no m2/"
    newest = (
        datetime.fromtimestamp(record.newest_mtime, tz=UTC).strftime("%Y-%m-%d")
        if record.newest_mtime is not None
        else "unknown"
    )
    return (
        f"Maven ran offline from snapshot {record.short} "
        f"({record.m2_bytes:,} bytes, newest file {newest})"
    )


def digest_of_meta(meta: Mapping[str, Any]) -> str:
    """The digest a run-meta payload carries under `arm_cache_baseline`, `""` for `unset`, an absent
    key or a record without one - "the run does not say", never a claim."""
    record = meta.get(ARM_CACHE_BASELINE_KEY)
    if not isinstance(record, Mapping):
        return ""
    digest = record.get("digest")
    return str(digest) if isinstance(digest, str) else ""
