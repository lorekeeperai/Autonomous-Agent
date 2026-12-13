"""Superseded AgentCore image tags: the listing logic behind `images/cleanup.sh`.

Every `extensions/agentcore/images/build.sh` tags `aa-agentcore-<runtime>:<YYYY-MM>-<sha>` (and moves
`:latest`), and every `deploy update` adds the ECR-named copy `<registry>/<prefix>/aa-agentcore-<runtime>:<tag>`
before pushing; neither removes the previous stamps. `plan(lines, keep)` reads `docker images --format '{{.Repository}}:{{.Tag}}'` lines and sorts them
into three buckets:

- `delete`: a tag whose repository is one of the five AgentCore images (local name or an ECR-named copy)
  with a `2026-` stamp that is **not** kept;
- `kept`: the same shape, kept - `keep` holds stamps (`[agentcore.deploy] image_tag`, the live tags of
  `deploy status`) or full tags;
- `skipped`: everything else - the parents `aa-*:2026-09`, `aa-base`, `node:24-bookworm`, the Maven images,
  `:latest`, `<none>:<none>`. Nothing in this bucket is ever named to `docker rmi`.

CLI: `python -m extensions.agentcore.image_cleanup --keep TAG [--keep TAG] [--dry-run] [--images-file F]`
prints one line per tag with its verdict and, unless `--dry-run`, runs `docker rmi <tag>` for each tag to
delete; `run` is injectable for the tests. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The five AgentCore images (`constants.IMAGE_NAMES`), with a `2026-` stamp, as a local name or as the
#: ECR-named copy `deploy` tags (`<registry>/<prefix>/aa-agentcore-<runtime>:<tag>`).
AGENTCORE_TAG = re.compile(
    r"^(?:[^\s/:]+(?::\d+)?/[^\s:]*?/?)?aa-agentcore-(business|architect|developer|arm|orchestrator):2026-"
)
#: What `docker images` is asked to print: one `repository:tag` per line.
IMAGES_FORMAT = "{{.Repository}}:{{.Tag}}"
#: `run`'s shape: `subprocess.run` or a recorder.
Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass
class CleanupPlan:
    """The verdict on every `docker images` line, in input order."""

    delete: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        """One `<verdict> <tag>` line per tag: `delete`, `keep  ` or `skip  `."""
        return (
            [f"delete {tag}" for tag in self.delete]
            + [f"keep   {tag}" for tag in self.kept]
            + [f"skip   {tag}" for tag in self.skipped]
        )


def _stamp(tag: str) -> str:
    """The text after the last `:` of a `repository:tag` line."""
    return tag.rsplit(":", 1)[-1]


def plan(lines: Iterable[str], keep: Collection[str]) -> CleanupPlan:
    """Sort `docker images --format '{{.Repository}}:{{.Tag}}'` lines into delete / kept / skipped.

    A line is a candidate when `AGENTCORE_TAG` matches it; it is kept when the whole tag or its stamp is
    in `keep`, deleted otherwise. Every other non-empty line is skipped. Blank lines are dropped.
    """
    keep_set = {k.strip() for k in keep if k and k.strip()}
    result = CleanupPlan()
    for raw in lines:
        tag = raw.strip()
        if not tag:
            continue
        if not AGENTCORE_TAG.match(tag):
            result.skipped.append(tag)
        elif tag in keep_set or _stamp(tag) in keep_set:
            result.kept.append(tag)
        else:
            result.delete.append(tag)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m extensions.agentcore.image_cleanup",
        description="List and delete superseded aa-agentcore-<runtime>:2026-* image tags.",
    )
    parser.add_argument(
        "--keep",
        action="append",
        required=True,
        metavar="TAG",
        help="a stamp (2026-11-868b1d8) or full tag never deleted; repeatable, at least one",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan, remove nothing")
    parser.add_argument(
        "--images-file",
        type=Path,
        metavar="F",
        help="read `repository:tag` lines from F instead of running `docker images`",
    )
    return parser


def _images_lines(images_file: Path | None, run: Runner) -> list[str]:
    if images_file is not None:
        return images_file.read_text(encoding="utf-8").splitlines()
    completed = run(
        ["docker", "images", "--format", IMAGES_FORMAT], capture_output=True, text=True, check=True
    )
    return str(completed.stdout).splitlines()


def main(argv: Sequence[str] | None = None, *, run: Runner = subprocess.run) -> int:
    """Print the plan; unless `--dry-run`, `docker rmi` each tag to delete. Exit 0."""
    args: Any = _parser().parse_args(list(argv) if argv is not None else None)
    result = plan(_images_lines(args.images_file, run), keep=args.keep)
    for line in result.lines():
        print(line)
    print(
        f"image_cleanup: {len(result.delete)} to delete, {len(result.kept)} kept, "
        f"{len(result.skipped)} skipped" + (" (dry run - nothing removed)" if args.dry_run else "")
    )
    if args.dry_run:
        return 0
    for tag in result.delete:
        completed = run(["docker", "rmi", tag], capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            print(
                f"image_cleanup: docker rmi {tag} failed: {str(completed.stderr).strip()}",
                file=sys.stderr,
            )
        else:
            print(f"removed {tag}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point
    sys.exit(main())
