"""The launch's free-space check.

A run writes under the runs root one tree and one build cache per arm, the gate's copies and the
installs inside them; a disk that fills during a gate fails its installs and invalidates the
gate's result. The margin is a stated figure: a many-repository run directory reaches about 30 GB,
and the gate's copies and installs come on top of it while the arms' trees are still there.

`measure` reads the file system holding the runs root and compares it with the margin
(`AA_MIN_FREE_DISK_GB`, default `DEFAULT_MIN_FREE_DISK_GB`; `0` switches the refusal off). The
harness prints `FreeDisk.line()`, refuses a launch with `FreeDisk.refusal()` before anything is
spent, and writes `FreeDisk.record()` into `run-meta.json` as `free_disk`. A disk that cannot be
measured is recorded as such and never refuses: the check must not cost a launch it cannot judge.

The figure can also be derived. At harness exit, before anything is cleaned,
`run_sizes` measures the run directory, each arm's tree and each arm's cache and the harness writes
the result into `run-meta.json` as `sizes`. The walk is a stat walk (allocated blocks, as `du`
counts; a hard link once; no link followed) under one time budget for the whole record
(`SIZE_WALK_BUDGET_S`): a walk the budget cut reads `partial: true` with the reason and what it
had counted, a tree that is not there reads zero with a reason. The
budget reaches every arm: each tree and cache that is there gets an equal share of what is left of
the budget when its walk starts (a walk that ends early leaves its rest to the ones after it), the
walks go trial by trial across the arms, and the budget grows with the trials an arm has
(`size_walk_budget`: `SIZE_WALK_BUDGET_S` a trial, `SIZE_WALK_BUDGET_MAX_S` at most). Each path is
reported on its own under `by_path`; a path no walk reached is named under `not_reached` and
reads no figure (`null`), not a zero. `suggested_margin` reads the
`sizes` of the runs recorded under the runs root and derives a margin - the largest run plus one
more copy of an arm (tree and cache) per gate slot, largest first, which is what the gates' copies
and their installs add while the arms' trees are still there (the run's recorded
`gate_width`, the default width where it recorded none). `measure` carries it and
`FreeDisk.line()` reports it as
information; the setting and its default stay what they are and the derived figure refuses nothing.

Standard library only (and `run_record`, which is too); `shutil.disk_usage` and the clock are injectable so the checks are tested
without a disk or a wait.
"""

from __future__ import annotations

import math
import os
import shutil
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomous_agent.harness import harness_config, run_record
from autonomous_agent.harness.gate_slots import DEFAULT_GATE_WIDTH

#: The environment variable the margin is read from pre-spend, in GB (1024^3 bytes).
MIN_FREE_DISK_ENV = "AA_MIN_FREE_DISK_GB"
#: A many-repository run directory reaches about 30 GB; the gate's copies and
#: installs are written while the arms' trees are still there.
DEFAULT_MIN_FREE_DISK_GB: float = harness_config.default("min_free_disk_gb", "docker")
#: What `min_free_gb` names as the origin of the margin when the variable is unset.
DEFAULT_SOURCE = "default"

#: The seconds one run's whole size record may take at harness exit. A stat walk reads about
#: 230,000 files a second on a local disk with the cache warm, about 24,000 a second cold, and
#: about 400 to 470 files a second on a network file system. So a
#: million-file run on a local disk is walked whole within the budget even cold, and on a network
#: file system the budget is what bounds the walk (about 25,000 files) and the record is partial.
SIZE_WALK_BUDGET_S = 60.0
#: The most a size record may take, however many trials the run has: the budget is
#: `SIZE_WALK_BUDGET_S` for each trial of the arm with the most trees, up to this.
SIZE_WALK_BUDGET_MAX_S = 180.0
#: How many entries a walk reads between two looks at the clock.
_CLOCK_EVERY = 256
#: The run record `suggested_margin` reads in each run directory (the harness's `RUN_META_NAME`).
RUN_META = run_record.RUN_RECORD_NAME
NOT_THERE = "not there at harness exit"

_GB = 1024**3
_MB = 1024**2


def _figure(gb: float) -> str:
    """A margin as it was given: `40`, `12.5` - never an exponent."""
    return f"{gb:.3f}".rstrip("0").rstrip(".")


def min_free_gb(env: Mapping[str, str]) -> tuple[float, str]:
    """The margin in GB and where it came from: `AA_MIN_FREE_DISK_GB` when set, else
    `DEFAULT_MIN_FREE_DISK_GB` - `(gb, source)`. A value that is not a finite number of at least 0
    is a `ValueError` naming the variable, as every settings knob of the harness refuses."""
    raw = env.get(MIN_FREE_DISK_ENV)
    if raw is None:
        # `[local.harness] min_free_disk_gb` under the operator's overlay.
        return float(harness_config.value("min_free_disk_gb", "docker")), DEFAULT_SOURCE
    try:
        margin = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{MIN_FREE_DISK_ENV}={raw!r} is not a number; the free-space margin is in GB "
            f"(default {DEFAULT_MIN_FREE_DISK_GB:g}, 0 switches the refusal off)"
        ) from exc
    if not math.isfinite(margin) or margin < 0:
        raise ValueError(
            f"{MIN_FREE_DISK_ENV}={raw!r}: the free-space margin is a finite number of GB, 0 or more"
        )
    return margin, MIN_FREE_DISK_ENV


@dataclass(frozen=True)
class FreeDisk:
    """What the launch measured: the path asked about, the free and total GB of the file system
    holding it (`None` when it could not be measured, with `error`), and the margin it was held
    against with its source."""

    path: str
    free_gb: float | None
    total_gb: float | None
    required_gb: float
    source: str
    error: str = ""
    #: `suggested_margin` of the runs recorded under the path; `None` without one.
    suggested: Mapping[str, Any] | None = None

    @property
    def ok(self) -> bool:
        """Free space at or over the margin - or nothing measured, which refuses nothing."""
        return self.free_gb is None or self.free_gb >= self.required_gb

    def line(self) -> str:
        """The launch line of a check that did not refuse."""
        if self.free_gb is None:
            return f"free disk: not measured at {self.path} ({self.error}); recorded, not refused"
        return (
            f"free disk: {self.free_gb:.1f} GB of {self.total_gb:.1f} GB at {self.path} "
            f"(margin {_figure(self.required_gb)} GB, {self.source})" + self._derived()
        )

    def _derived(self) -> str:
        """The margin the recorded runs give, as information; `""` without one."""
        found = self.suggested
        if not found:
            return ""
        runs = found["runs"]
        cut = f", {found['partial_runs']} of them measured in part" if found["partial_runs"] else ""
        copies = int(found.get("gate_copies", 1))
        added = (
            f"its {copies} largest arms {_figure(found['gate_copies_gb'])} GB, one per gate slot"
            if copies > 1
            else f"its largest arm {_figure(found['largest_arm_gb'])} GB"
        )
        return (
            f"; margin derived from {runs} recorded run{'s' if runs != 1 else ''}{cut}: "
            f"{_figure(found['suggested_gb'])} GB (largest run {_figure(found['largest_run_gb'])} "
            f"GB + {added}; information, the setting decides)"
        )

    def refusal(self) -> str:
        """Why the launch is refused, with the figures and what frees space; `""` when it is not."""
        if self.ok:
            return ""
        return (
            f"free disk: REFUSED - {self.free_gb:.1f} GB free of {self.total_gb:.1f} GB at "
            f"{self.path}, under the margin of {_figure(self.required_gb)} GB ({self.source}). A run "
            "writes one tree and one build cache per arm plus the gate's copies and installs under "
            "the runs root, and a disk that fills during a gate leaves its rows unmeasured. Free "
            "space first - the arm caches and worktrees of completed runs (runbook §1.0, §9), the "
            f"image build cache (`docker builder prune -f`) - or set {MIN_FREE_DISK_ENV} "
            "(GB; 0 switches this refusal off)."
        )

    def record(self) -> dict[str, Any]:
        """The `free_disk` block of `run-meta.json`."""
        out: dict[str, Any] = {
            "path": self.path,
            "free_gb": self.free_gb,
            "total_gb": self.total_gb,
            "required_gb": self.required_gb,
            "source": self.source,
            "ok": self.ok,
        }
        if self.error:
            out["error"] = self.error
        if self.suggested:
            out["suggested_margin"] = dict(self.suggested)
        return out


def _existing(path: Path) -> Path:
    """`path`, or its nearest ancestor that exists: a runs root not created yet is measured where
    it will be made."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return path


def measure(
    path: Path,
    env: Mapping[str, str],
    *,
    disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
) -> FreeDisk:
    """The free space of the file system holding `path` against the margin `env` gives. Raises
    only what `min_free_gb` raises (a misspelt margin); a disk that cannot be read is a `FreeDisk`
    with no figures and the error."""
    required, source = min_free_gb(env)
    try:
        usage = disk_usage(_existing(path))
        free, total = round(int(usage.free) / _GB, 1), round(int(usage.total) / _GB, 1)
    except (OSError, ValueError, AttributeError) as exc:
        return FreeDisk(str(path), None, None, required, source, f"{type(exc).__name__}: {exc}")
    return FreeDisk(str(path), free, total, required, source, suggested=suggested_margin(path))


def _budget_reason(budget_s: float | None) -> str:
    return f"the time budget of the size walk ({_figure(budget_s or 0)} s) was reached"


def _share_reason(budget_s: float | None) -> str:
    return f"its share of the time budget of the size walk ({_figure(budget_s or 0)} s) was reached"


def size_walk_budget(trials: int) -> float:
    """The seconds one run's size record may take: `SIZE_WALK_BUDGET_S` for each trial
    of the arm with the most trees, `SIZE_WALK_BUDGET_MAX_S` at most."""
    return min(SIZE_WALK_BUDGET_S * max(int(trials), 1), SIZE_WALK_BUDGET_MAX_S)


def tree_size(
    path: Path,
    *,
    deadline: float | None = None,
    budget_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    skip: Iterable[Path] = (),
    seen: set[tuple[int, int]] | None = None,
    run_deadline: float | None = None,
) -> dict[str, Any]:
    """The size of the tree at `path` as `du` counts it: `{mb, files, seconds}` - allocated blocks
    of the files and the directories under it summed over a stat walk, a file with several hard
    links once (`seen` shares that across
    walks), no link followed, the directories in `skip` not entered. A walk that reaches
    `deadline` (a `clock` reading; `budget_s` is only named in the reason) stops and reads
    `partial: true` with the `reason` and what it had counted; so does one that met a directory
    it could not read. A path that is not a directory reads zero with a `reason`. Never raises.

    `run_deadline` is the end of the whole record's budget when `deadline` is this
    walk's share of it: a walk cut at `deadline` before `run_deadline` says its share was reached.
    A walk that never started - the budget was spent before it - carries `not_reached: true`."""
    started = clock()
    skipped = {os.fspath(p) for p in skip}
    seen = seen if seen is not None else set()
    size = files = unreadable = 0
    cut = ""
    if not os.path.isdir(path) or os.path.islink(path):
        return {"mb": 0, "files": 0, "seconds": 0.0, "reason": NOT_THERE}
    unstarted = deadline is not None and started >= deadline
    if unstarted:
        cut = _budget_reason(budget_s) + " before this walk started"
    stack = [] if cut else [os.fspath(path)]
    read = 0
    while stack and not cut:
        try:
            entries = os.scandir(stack.pop())
        except OSError:
            unreadable += 1
            continue
        with entries:
            for entry in entries:
                read += 1
                if deadline is not None and read % _CLOCK_EVERY == 0:
                    now = clock()
                    if now >= deadline:
                        whole = run_deadline is None or now >= run_deadline
                        cut = _budget_reason(budget_s) if whole else _share_reason(budget_s)
                        break
                try:
                    stat = entry.stat(follow_symlinks=False)
                    if entry.is_dir(follow_symlinks=False):
                        if entry.path not in skipped:
                            stack.append(entry.path)
                            size += getattr(stat, "st_blocks", 0) * 512
                        continue
                except OSError:
                    unreadable += 1
                    continue
                if stat.st_nlink > 1:
                    key = (stat.st_dev, stat.st_ino)
                    if key in seen:
                        continue
                    seen.add(key)
                files += 1
                size += getattr(stat, "st_blocks", 0) * 512 or stat.st_size
    out: dict[str, Any] = {
        "mb": round(size / _MB, 1),
        "files": files,
        "seconds": round(max(clock() - started, 0.0), 2),
    }
    if cut or unreadable:
        out["partial"] = True
        out["reason"] = cut or f"{unreadable} entries could not be read"
        if cut and unreadable:
            out["reason"] += f"; {unreadable} entries could not be read"
    if unstarted:
        out["not_reached"] = True
    return out


def _sum(
    paths: Sequence[Path], walks: Sequence[Mapping[str, Any]], *, whole: bool = False
) -> dict[str, Any]:
    """Several walks as one record: the figures summed, `paths` listed, `partial` if any was -
    zero with `NOT_THERE` when no path exists. Each path's own walk is under
    `by_path` (`{path, mb, files, seconds}` and `partial` / `reason` when cut); the paths no walk
    reached are listed under `not_reached` and named in `reason`, and a record none of whose
    paths was reached reads `mb` and `files` `None` - no figure, not a zero. `reason` otherwise
    names the first path that was cut. `whole` (the run directory's record) keeps the sums as
    numbers and carries no `by_path`."""
    there = [(p, w) for p, w in zip(paths, walks, strict=True) if w.get("reason") != NOT_THERE]
    if not there:
        return {"paths": [str(p) for p in paths], "mb": 0, "files": 0, "reason": NOT_THERE}
    missed = [p for p, w in there if w.get("not_reached")]
    out: dict[str, Any] = {
        "paths": [str(p) for p, _ in there],
        "mb": round(sum(w["mb"] for _, w in there), 1),
        "files": sum(w["files"] for _, w in there),
        "seconds": round(sum(w["seconds"] for _, w in there), 2),
    }
    if not whole:
        out["by_path"] = [
            {
                "path": str(p),
                **{k: v for k, v in w.items() if k != "not_reached"},
                **(
                    {"mb": None, "files": None, "not_reached": True} if w.get("not_reached") else {}
                ),
            }
            for p, w in there
        ]
        if len(missed) == len(there):
            out["mb"] = out["files"] = None
    cut = next(((p, w["reason"]) for p, w in there if w.get("partial")), None)
    if missed:
        started = "this walk" if len(missed) == 1 else "these walks"
        reason = next(w["reason"] for _, w in there if w.get("not_reached"))
        out["partial"] = True
        out["not_reached"] = [str(p) for p in missed]
        out["reason"] = f"not reached: {', '.join(p.name for p in missed)} - " + reason.replace(
            "this walk", started
        )
    elif cut is not None:
        out["partial"] = True
        out["reason"] = cut[1] if whole else f"{cut[0].name}: {cut[1]}"
    return out


def _inside(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def run_sizes(
    run_dir: Path,
    worktrees: Mapping[str, Any],
    arms: Sequence[str],
    *,
    budget_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """The `sizes` block of `run-meta.json`, measured at harness exit before anything is
    cleaned: `run_dir` (the whole run directory, the trees and caches under it included), `trees`
    and `caches` (`{arm: {paths, mb, files, seconds, by_path}}`), `total_mb` (the run directory
    plus every tree and cache that lives outside it), `budget_s`, `seconds` and `partial`.

    An arm's trees are the path the run recorded for it (`worktrees`: a tree may live outside the
    run directory) and every `wt-<arm>-<trial>` under the run directory; its caches are
    `cache-<arm>-<trial>` beside each tree. All walks share one budget: `budget_s` seconds, by
    default `size_walk_budget` of the most trees an arm has. The budget reaches every
    arm: the walks go trial by trial across the arms (every arm's first tree and cache, then every
    arm's second), and each walk of a path that is there may use an equal share of what is left
    when it starts - the run directory's own remainder is one share, the last. What a share or
    the budget cut is `partial: true` with the reason, each path's walk is under `by_path`, and
    a path no walk reached is listed under `not_reached` (in its arm's record and at the top)
    and reads no figure. Never raises."""
    started = clock()
    seen: set[tuple[int, int]] = set()
    walked: list[tuple[Path, Mapping[str, Any]]] = []
    found: dict[str, list[Path]] = {}
    for arm in arms:
        recorded = worktrees.get(arm)
        paths: list[Path] = [Path(recorded)] if isinstance(recorded, str) and recorded else []
        try:
            under = sorted(p for p in run_dir.glob(f"wt-{arm}-*") if p.is_dir())
        except OSError:
            under = []
        # One tree once, however it is spelled (a relative run directory, a linked runs root).
        real = {os.path.realpath(p) for p in paths}
        paths += [p for p in under if os.path.realpath(p) not in real]
        found[arm] = paths or [run_dir / f"wt-{arm}-1"]

    def there(path: Path) -> bool:
        return os.path.isdir(path) and not os.path.islink(path)

    def cache_of(tree: Path) -> Path:
        # `abx_harness.cache_dir`: the trial's caches sit beside its tree, named after it.
        return tree.parent / f"cache-{tree.name.removeprefix('wt-')}"

    budget = (
        float(budget_s)
        if budget_s is not None
        else size_walk_budget(max((sum(there(p) for p in ps) for ps in found.values()), default=1))
    )
    deadline = started + budget
    # Trial by trial across the arms: no arm's second tree is walked before another arm's first.
    order = [
        path
        for index in range(max((len(ps) for ps in found.values()), default=0))
        for arm in arms
        if index < len(found[arm])
        for path in (found[arm][index], cache_of(found[arm][index]))
    ]
    left = sum(there(p) for p in order) + 1  # the run directory's remainder is the last share
    walks: dict[Path, dict[str, Any]] = {}
    for path in order:
        if path in walks:
            continue
        share = None
        if there(path):
            now = clock()
            share = min(deadline, now + max(deadline - now, 0.0) / left)
            left -= 1
        walks[path] = tree_size(
            path,
            deadline=share if share is not None else deadline,
            budget_s=budget,
            clock=clock,
            seen=seen,
            run_deadline=deadline,
        )
        walked.append((path, walks[path]))
    trees = {arm: _sum(found[arm], [walks[p] for p in found[arm]]) for arm in arms}
    caches = {
        arm: _sum([cache_of(p) for p in found[arm]], [walks[cache_of(p)] for p in found[arm]])
        for arm in arms
    }
    inside = [(p, w) for p, w in walked if _inside(p, run_dir)]
    rest = tree_size(
        run_dir,
        deadline=deadline,
        budget_s=budget,
        clock=clock,
        skip=[p for p, _ in inside],
        seen=seen,
    )
    whole = _sum([run_dir, *(p for p, _ in inside)], [rest, *(w for _, w in inside)], whole=True)
    whole.pop("paths")
    whole.pop("not_reached", None)
    if rest.get("not_reached"):
        whole["reason"] = rest["reason"]
    outside = [w for p, w in walked if not _inside(p, run_dir)]
    missed = [str(p) for p, w in (*walked, (run_dir, rest)) if w.get("not_reached")]
    out: dict[str, Any] = {
        "budget_s": budget,
        "seconds": round(max(clock() - started, 0.0), 2),
        "partial": any(w.get("partial") for w in (rest, *(w for _, w in walked))),
        "total_mb": round(whole["mb"] + sum(w["mb"] for w in outside), 1),
        "run_dir": {"path": str(run_dir), **whole},
        "trees": trees,
        "caches": caches,
    }
    if missed:
        out["not_reached"] = missed
    return out


def sizes_line(sizes: Mapping[str, Any]) -> str:
    """The harness-exit line of a size record: the total, the run directory, each arm's tree and
    cache, and - when the budget cut a walk - `partial:` with the paths that were cut and the
    reason, and `not reached:` with the paths no walk started."""

    def gb(entry: Mapping[str, Any]) -> str:
        if entry.get("mb") is None:
            return "not reached"
        return f"{entry['mb'] / 1024:.1f} GB" + (" (partial)" if entry.get("partial") else "")

    arms = "; ".join(
        f"arm {arm} tree {gb(tree)}, cache {gb(sizes['caches'][arm])}"
        for arm, tree in sizes["trees"].items()
    )
    entries = (*sizes["trees"].values(), *sizes["caches"].values())
    cut = [
        (Path(str(walk["path"])).name, str(walk.get("reason")))
        for entry in entries
        for walk in entry.get("by_path") or ()
        if walk.get("partial") and not walk.get("not_reached")
    ]
    run_dir = sizes["run_dir"]
    missed = [Path(str(path)).name for path in sizes.get("not_reached") or ()]
    if run_dir.get("partial") and not cut and not missed:
        # A record without `by_path`, or only the run directory's remainder was cut.
        first = next((e["reason"] for e in (run_dir, *entries) if e.get("partial")), "")
        cut = [("run directory", str(first))]
    return (
        f"run sizes: {sizes['total_mb'] / 1024:.1f} GB in all, run directory "
        f"{gb(run_dir)}; {arms} - walked in {sizes['seconds']:.1f} s"
        + (f"; partial: {', '.join(name for name, _ in cut)} - {cut[0][1]}" if cut else "")
        + (f"; not reached: {', '.join(missed)}" if missed else "")
    )


def _mb(entry: Any) -> float:
    value = entry.get("mb") if isinstance(entry, Mapping) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _recorded_width(record: Mapping[str, Any]) -> int:
    """The gate width a run recorded (`gate_width`), `DEFAULT_GATE_WIDTH` where it recorded none
    or something that is no positive integer."""
    width = record.get("gate_width")
    if isinstance(width, int) and not isinstance(width, bool) and width >= 1:
        return width
    return DEFAULT_GATE_WIDTH


def suggested_margin(runs_root: Path) -> dict[str, Any] | None:
    """A margin derived from the runs recorded under `runs_root`: over every run whose
    `run-meta.json` holds `sizes`, the largest of *the run's total plus one more copy of an arm
    (tree and cache) per gate slot* - a gate works in a copy of an arm's tree and installs into it
    while every arm's tree is still there - rounded up to a whole GB.
    The slots are the run's recorded `gate_width` (`DEFAULT_GATE_WIDTH` where it recorded none):
    that many gates ran at once, each in a copy of a different arm, so the copies are the run's
    largest arms, one per slot and no more than it had arms.
    `{suggested_gb, runs, partial_runs, largest_run, largest_run_gb,
    largest_arm_gb, gate_width, gate_copies, gate_copies_gb}`; `partial_runs` counts the runs
    whose walk was cut (their figures are lower bounds). `None` when no run recorded its sizes
    or the root cannot be read. Information for the free-space line: it sets nothing."""
    best: tuple[float, str, float, float, int, int, float] | None = None
    runs = partial = 0
    try:
        candidates = sorted(p for p in runs_root.iterdir() if p.is_dir())
    except OSError:
        return None
    for run in candidates:
        record = run_record.read_run_record(run)
        sizes = record.get("sizes")
        if not isinstance(sizes, Mapping) or not _mb({"mb": sizes.get("total_mb")}):
            continue
        runs += 1
        partial += 1 if sizes.get("partial") else 0
        trees, caches = sizes.get("trees"), sizes.get("caches")
        trees = trees if isinstance(trees, Mapping) else {}
        caches = caches if isinstance(caches, Mapping) else {}
        arms = sorted((_mb(trees.get(a)) + _mb(caches.get(a)) for a in trees), reverse=True)
        width = _recorded_width(record)
        copies = arms[:width]
        total = _mb({"mb": sizes.get("total_mb")})
        if best is None or total + sum(copies) > best[0]:
            best = (
                total + sum(copies),
                run.name,
                total,
                arms[0] if arms else 0.0,
                width,
                max(len(copies), 1),
                sum(copies),
            )
    if best is None:
        return None
    return {
        "suggested_gb": float(math.ceil(best[0] / 1024)),
        "runs": runs,
        "partial_runs": partial,
        "largest_run": best[1],
        "largest_run_gb": round(best[2] / 1024, 1),
        "largest_arm_gb": round(best[3] / 1024, 1),
        "gate_width": best[4],
        "gate_copies": best[5],
        "gate_copies_gb": round(best[6] / 1024, 1),
    }
