"""Rebuild a trial's worktree from the pin plus its patch.

    ./.venv/bin/python -m autonomous_agent.harness.restore_worktree --run-dir DIR (--trial b-1 ... | --all)
                                                      [--corpus-root P] [--sha SHA] [--force]
                                                      [--chown RUNTIME]

**What it is for.** A run whose worktrees were removed keeps the tree an arm produced only as
`diff-<arm>-<n>.patch`. A legacy patch's new-file sections carry no mode line and no hunk header,
which `git apply` refuses; they are normalised first. Where a removal left a residue directory
(root-owned container output such as `target/`, with no source in it), the residue is merged
back into the rebuilt tree.

**What a restored tree is, and is not.** A registered worktree of the corpus at the run's pin,
with the patch applied - the tracked hunks as changes to tracked files, the new files as
untracked files, exactly as the arm left them - and, when a residue directory stood in its place,
that residue's contents moved back in (container output such as `ts-*/target/` and
`.parity-scratch/`, which the restored source tree does not have; where both hold a path the
restored source wins). It is **not** the tree the arm left: nothing that was not in the patch or
the residue can come back. `RESTORED.md` in the tree says so, with the date, the patch, the SHA.

**Ownership.** `--chown RUNTIME` runs `maven.restore_ownership` (a throwaway container `chown`)
on the residue before it is moved and on the finished tree, so what the operator keeps is theirs.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from autonomous_agent.harness import run_record
from autonomous_agent.harness.corpus import (
    _git,
    get_corpus,
    make_worktree,
    new_file_section,
    remove_worktree,
)
from autonomous_agent.harness.corpus import (
    corpus_root as default_corpus_root,
)
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY
from autonomous_agent.harness.maven import restore_ownership

RESTORED_NOTE = "RESTORED.md"
RESIDUE_SUFFIX = ".residue"
#: Both spellings of the run's metadata file.
_RUN_META_NAMES = run_record.RUN_RECORD_NAMES

EXIT_RESTORED = 0
EXIT_REFUSED = 1
EXIT_PREFLIGHT = 2

_HEADER = re.compile(r"^diff --git a/(?P<a>.*) b/(?P<b>.*)$")


def normalise_legacy_patch(text: str) -> str:
    """Rewrite legacy synthesised new-file sections into applicable hunks.

    A legacy section is `diff --git a/<p> b/<p>`, `--- /dev/null`, `+++ b/<p>`, then bare `+`
    lines - no `new file mode`, no `@@`. It becomes `corpus.new_file_section(<p>, body)`, the form
    `capture_diff` emits, so the two cannot drift. Sections that already carry a
    hunk header - tracked changes, git-made new-file hunks, deletions - pass through untouched, and
    the function is idempotent. The legacy form could not record a missing trailing newline, so a
    restored new file always ends in one.
    """
    out: list[str] = []
    for section in re.split(r"(?m)^(?=diff --git )", text):
        if not section:
            continue
        lines = section.split("\n")
        header = _HEADER.match(lines[0])
        has_hunk = any(ln.startswith("@@") for ln in lines)
        is_new = "--- /dev/null" in lines[1:4]
        if header is None or has_hunk or not is_new:
            out.append(section)
            continue
        body_lines = [
            ln[1:] for ln in lines[1:] if ln.startswith("+") and not ln.startswith("+++ ")
        ]
        body = "\n".join(body_lines) + ("\n" if body_lines else "")
        out.append(new_file_section(header.group("b"), body))
    return "".join(out)


def read_run_meta(run_dir: Path) -> dict[str, object]:
    """The run's metadata under either name, or `{}` when neither exists or parses."""
    return dict(run_record.read_run_record(run_dir))


def _merge_into(src: Path, dst: Path) -> list[str]:
    """Move every entry of `src` into `dst` that `dst` lacks, recursing into shared directories.

    A path both hold stays as `dst` has it - the restored source - and the residue copy is left to
    be removed with the residue. Returns the relative paths that moved.
    """
    moved: list[str] = []
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if not target.exists():
            shutil.move(str(entry), str(target))
            moved.append(entry.name)
        elif entry.is_dir() and target.is_dir():
            moved.extend(f"{entry.name}/{m}" for m in _merge_into(entry, target))
    return moved


def restore(
    run_dir: Path,
    trial: str,
    *,
    corpus_root: Path | None = None,
    sha: str | None = None,
    force: bool = False,
    chown: str | None = None,
) -> Path:
    """Rebuild `wt-<trial>` under `run_dir`. Returns the worktree path.

    Raises `FileNotFoundError` when the patch is missing, `FileExistsError` when a real worktree
    (one with `.git`) already stands there and `force` is false, and whatever `git` raises when
    the normalised patch does not apply even with `--3way`.
    """
    patch = run_dir / f"diff-{trial}.patch"
    if not patch.exists():
        raise FileNotFoundError(patch)
    meta = read_run_meta(run_dir)
    corpus = get_corpus(str(meta["corpus"]) if meta.get("corpus") else None)
    root = corpus_root or Path(str(meta.get("corpus_root") or default_corpus_root(corpus)))
    pin = sha or str(meta.get("pinned_sha") or corpus.pinned_sha)
    dest = run_dir / f"wt-{trial}"

    residue: Path | None = None
    ownership: list[str] = []
    if dest.exists():
        if (dest / ".git").exists():
            if not force:
                raise FileExistsError(dest)
            remove_worktree(root, dest)
        else:
            if chown:
                ownership.append(f"residue: {restore_ownership(dest, chown)}")
            residue = dest.with_name(dest.name + RESIDUE_SUFFIX)
            if residue.exists():
                shutil.rmtree(residue, ignore_errors=True)
            dest.rename(residue)

    make_worktree(root, dest, pin, overlay=JAVA21_OVERLAY)
    raw = patch.read_text(encoding="utf-8", errors="replace")
    normalised = normalise_legacy_patch(raw)
    legacy_sections = normalised.count("new file mode") - raw.count("new file mode")
    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as tmp:
        tmp.write(normalised)
        tmp_path = Path(tmp.name)
    try:
        try:
            _git("apply", "--whitespace=nowarn", str(tmp_path), cwd=dest)
        except Exception:  # noqa: BLE001 - one retry with a three-way merge, then let it raise
            _git("apply", "--3way", "--whitespace=nowarn", str(tmp_path), cwd=dest)
    finally:
        tmp_path.unlink(missing_ok=True)

    moved: list[str] = []
    if residue is not None:
        moved = _merge_into(residue, dest)
        shutil.rmtree(residue, ignore_errors=True)
    if chown:
        ownership.append(f"tree: {restore_ownership(dest, chown)}")

    stamp = datetime.now(tz=UTC).strftime("%d/%m/%Y %H:%M UTC")
    sections = raw.count("\ndiff --git ") + (1 if raw.startswith("diff --git ") else 0)
    note = [
        f"# Reconstructed worktree — `{dest.name}`",
        "",
        f"Reconstructed on {stamp} by `python -m autonomous_agent.harness.restore_worktree` from:",
        "",
        f"- corpus: `{root}` at `{pin}`",
        (
            f"- patch: `{patch.name}` ({patch.stat().st_size:,} B, {sections} file sections; "
            f"{legacy_sections} legacy new-file section(s) normalised into applicable hunks)"
        ),
        (
            f"- residue merged back: {len(moved)} path(s) from `{dest.name}{RESIDUE_SUFFIX}` "
            f"(container output such as `target/` and `.parity-scratch/`)"
            if residue is not None
            else "- no residue stood here"
        ),
        (f"- ownership: {'; '.join(ownership)}" if ownership else "- ownership: not changed"),
        "",
        "**This is a reconstruction, not the tree the arm left.** The harness removed that tree at",
        "teardown (every run until 18/09/2026; worktrees are kept by default since). What stands",
        "here is the pinned corpus plus the captured patch - tracked changes applied, new files as",
        "untracked files - with the gate's and the build containers' output moved back in. Nothing absent",
        "from the patch or the residue could return.",
        "",
        f"Read it with `git -C {dest} status --short` and `git -C {dest} diff {pin}`.",
        "",
    ]
    (dest / RESTORED_NOTE).write_text("\n".join(note), encoding="utf-8")
    return dest


def _trials_of(run_dir: Path) -> list[str]:
    return sorted(p.name[len("diff-") : -len(".patch")] for p in run_dir.glob("diff-*.patch"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="autonomous_agent.harness.restore_worktree",
        description="Rebuild a trial's worktree from the corpus pin plus its captured patch.",
    )
    ap.add_argument("--run-dir", type=Path, required=True, help="the harness run directory")
    ap.add_argument("--trial", action="append", default=[], help="arm-n, e.g. b-1 (repeatable)")
    ap.add_argument("--all", action="store_true", help="every diff-*.patch in the run directory")
    ap.add_argument(
        "--corpus-root",
        type=Path,
        default=None,
        help="the corpus clone (default: run-meta, else the registry)",
    )
    ap.add_argument(
        "--sha", default=None, help="the pin (default: run-meta pinned_sha, else the registry)"
    )
    ap.add_argument("--force", action="store_true", help="replace an existing worktree")
    ap.add_argument(
        "--chown",
        default=None,
        metavar="RUNTIME",
        help="container runtime for the ownership fix-up",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"no run directory at {run_dir}", file=sys.stderr)
        return EXIT_PREFLIGHT
    if not read_run_meta(run_dir):
        print(f"no run-meta.json (or run_meta.json) in {run_dir}", file=sys.stderr)
        return EXIT_PREFLIGHT
    trials = _trials_of(run_dir) if args.all else list(args.trial)
    if not trials:
        print("nothing to restore: pass --trial ARM-N or --all", file=sys.stderr)
        return EXIT_PREFLIGHT
    missing = [t for t in trials if not (run_dir / f"diff-{t}.patch").exists()]
    if missing:
        print(f"no patch for: {', '.join(missing)}", file=sys.stderr)
        return EXIT_PREFLIGHT

    code = EXIT_RESTORED
    for trial in trials:
        try:
            dest = restore(
                run_dir,
                trial,
                corpus_root=args.corpus_root,
                sha=args.sha,
                force=args.force,
                chown=args.chown,
            )
        except FileExistsError as exc:
            print(
                f"{trial}: refused - {exc} exists and is a worktree (pass --force)", file=sys.stderr
            )
            code = max(code, EXIT_REFUSED)
            continue
        print(f"{trial}: restored {dest}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
